// SC4-HUB velocity streaming test (MOVES THE CRANE: small X motion, zero net travel).
//
// Streams X velocity commands the way gantry_controller does, at a chosen rate,
// and logs, for every write, the return code and the move buffers the drive
// reports as free, plus read/write times and the measured motor response.
// Used to study the 16-move buffer and the command-to-motor lag.
//
// Safety: aborts (zero velocity, NodeStop, disable) if the cart leaves a box of
// +-limit_mm around its start, if the hub E-stop input (node 1 input A, active
// low) trips, or on Ctrl+C. Always ends at zero velocity and disables the motors.
// Run only with the crane stack stopped, the cart jogged to mid-workspace, and
// someone at the E-stop.
//
// Build:  g++ -std=c++20 -O2 -I$HOME/teknic/linux/Linux_Software/sFoundation/inc/inc-pub
//             sc4_motion_bench.cpp -o sc4_motion_bench -lsFoundation20 -lpthread
// Usage:  ./sc4_motion_bench --rate 100 --style 0 --mode seq --csv out.csv
//   --rate HZ         command rate (default 100)
//   --style N         velocity move style byte: 0 = MG_MOVE_VEL_STYLE (what the
//                     controller really sends today), 16 = MG_MOVE_VEL_IMMEDIATE
//   --mode seq|par    seq: one thread does all reads/writes in turn (today);
//                     par: one thread per motor, overlapped on the network
//   --vel-every N     read VelMeasured every N cycles (default 1)
//   --vmax MM_S       peak X speed (default 100, capped at 150)
//   --limit MM        abort box half-width (default 40, capped at 60)
//   --baud B          network rate (default 230400)
//   --queue N         sFoundation commands in flight (default 6)
//   --dedupe MS       only write a velocity when it changes by >0.5 count/s, or
//                     at least every MS ms as a keepalive (0 = write every cycle)
//   --profile short|long   short (default): sine + steps, +-16 mm at 100 mm/s.
//                     long: +stroke, -stroke, back to start, trapezoidal legs
//   --stroke MM       long profile half-stroke (default 250, max 300)
//   --accel MM_S2     long profile acceleration (default 1000)
//   --csv PATH        per-cycle log
//   --home A,B        home offsets (counts) from the controller's last homing;
//   --expect X,Y      with --home: refuse to start unless the cart is within 20 mm
//                     of (X, Y) mm, and abort if it leaves the workspace margin box
#include "pubSysCls.h"
#include "lnkAccessAPI.h"
#include "pubCpmAPI.h"
#include "pubIscAPI.h"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <time.h>
#include <vector>

using namespace sFnd;
using clk = std::chrono::steady_clock;

static constexpr double COUNTS_PER_REV = 800.0;
static constexpr double R_EFF = 0.01989 / 5.0;      // m per motor rad
static constexpr double MAX_ACCEL_RPM_S = 100000.0;  // as gantry_controller
static constexpr double MAX_MOTOR_RPM = 2800.0;

static std::atomic<bool> g_stop{false};
static void on_signal(int) {g_stop = true;}

static double now_s()
{
  return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

// X velocity profile (m/s): 2 s sine at 2 Hz (travel 0..2v/omega, about 16 mm at
// 100 mm/s), 0.5 s rest, 2 s of +-v steps of 0.25 s (half-length first and last
// step, so net travel is zero and the excursion is at most v*0.125 s), 0.5 s rest.
static double profile_vx(double t, double v)
{
  if (t < 2.0) {return v * std::sin(2.0 * M_PI * 2.0 * t);}
  if (t < 2.5) {return 0.0;}
  if (t < 4.5) {
    const double T = 0.25;
    const int k = static_cast<int>(std::floor((t - 2.5 + T / 2) / T));
    return (k % 2 == 0) ? v : -v;
  }
  return 0.0;
}

// Long-stroke profile: from the start, +stroke, then to -stroke, then back to
// the start (net zero), each leg trapezoidal (or triangular) at vmax and accel,
// with a dwell between legs.
struct Leg {double t0, d, v, a, T;};
static std::vector<Leg> g_legs;
static double g_profile_s = 5.0;
static void build_long_profile(double stroke_m, double v, double a, double dwell)
{
  const double dists[3] = {stroke_m, -2.0 * stroke_m, stroke_m};
  double t = 0.0;
  for (double d : dists) {
    const double D = std::abs(d);
    double vp = v;
    double T;
    if (D < v * v / a) {vp = std::sqrt(D * a); T = 2.0 * vp / a;}  // triangle
    else {T = D / v + v / a;}
    g_legs.push_back({t, d, vp, a, T});
    t += T + dwell;
  }
  g_profile_s = t;
}
static double long_profile_vx(double t)
{
  for (const auto & L : g_legs) {
    if (t < L.t0 || t >= L.t0 + L.T) {continue;}
    const double u = t - L.t0;
    const double vel = std::min({L.v, L.a * u, L.a * (L.T - u)});
    return (L.d >= 0.0 ? 1.0 : -1.0) * vel;
  }
  return 0.0;
}

struct Motor
{
  INode * n;
  multiaddr addr;
  double pos_counts = 0, vel_rpm = 0;
  double cmd_cps = 0;
  cnErrCode werr = MN_OK;
  nodelong bufs = -1;
  double rd_ms = 0, wr_ms = 0;
  bool read_ok = true;
  double last_sent_cps = 1e18;
  clk::time_point last_sent_t{};
  bool wrote = false;
};

int main(int argc, char ** argv)
{
  double rate = 100, vmax_mm = 100, limit_mm = -1, stroke_mm = 250, accel_mm = 1000;
  std::string profile = "short";
  int style = 0, vel_every = 1, baud = 230400, queue = 6;
  double dedupe_ms = 0;
  std::string mode = "seq", csv_path;
  bool have_home = false, have_expect = false;
  double home_a = 0, home_b = 0, expect_x = 0, expect_y = 0;
  const double WS_MIN_MM = 30.0, WS_MAX_MM = 1060.0;   // workspace 0..1090 with margin
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string k = argv[i], v = argv[i + 1];
    if (k == "--rate") {rate = std::stod(v);}
    else if (k == "--style") {style = std::stoi(v);}
    else if (k == "--mode") {mode = v;}
    else if (k == "--vel-every") {vel_every = std::max(1, std::stoi(v));}
    else if (k == "--vmax") {vmax_mm = std::stod(v);}
    else if (k == "--limit") {limit_mm = std::stod(v);}
    else if (k == "--profile") {profile = v;}
    else if (k == "--stroke") {stroke_mm = std::stod(v);}
    else if (k == "--accel") {accel_mm = std::stod(v);}
    else if (k == "--baud") {baud = std::stoi(v);}
    else if (k == "--queue") {queue = std::stoi(v);}
    else if (k == "--csv") {csv_path = v;}
    else if (k == "--dedupe") {dedupe_ms = std::stod(v);}
    else if (k == "--home") {have_home = std::sscanf(v.c_str(), "%lf,%lf", &home_a, &home_b) == 2;}
    else if (k == "--expect") {have_expect = std::sscanf(v.c_str(), "%lf,%lf", &expect_x, &expect_y) == 2;}
    else {std::fprintf(stderr, "unknown arg %s\n", k.c_str()); return 2;}
  }
  if (mode != "seq" && mode != "par") {std::fprintf(stderr, "--mode seq|par\n"); return 2;}
  if (profile == "short") {
    vmax_mm = std::min(150.0, vmax_mm);
    limit_mm = limit_mm < 0 ? 40.0 : std::min(60.0, limit_mm);
  } else if (profile == "long") {
    vmax_mm = std::min(400.0, vmax_mm);
    stroke_mm = std::clamp(stroke_mm, 10.0, 300.0);
    accel_mm = std::clamp(accel_mm, 100.0, 5000.0);
    limit_mm = limit_mm < 0 ? stroke_mm + 30.0 : std::min(stroke_mm + 60.0, limit_mm);
    build_long_profile(stroke_mm / 1000.0, vmax_mm / 1000.0, accel_mm / 1000.0, 0.3);
  } else {std::fprintf(stderr, "--profile short|long\n"); return 2;}
  // The long profile moves far enough that the absolute workspace check is required.
  bool need_home = profile == "long";
  if (rate < 10 || rate > 1000) {std::fprintf(stderr, "--rate 10..1000\n"); return 2;}
  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);

  FILE * csv = csv_path.empty() ? nullptr : std::fopen(csv_path.c_str(), "w");
  if (csv) {
    std::fprintf(csv,
      "t_s,cycle,cmd_vx_mm_s,cmd_a_cps,cmd_b_cps,werr_a,werr_b,bufs_a,bufs_b,"
      "rd_a_ms,rd_b_ms,wr_a_ms,wr_b_ms,cycle_work_ms,late_ms,pos_a,pos_b,vel_a_rpm,vel_b_rpm,"
      "vel_read,x_mm,y_mm,wrote_a,wrote_b\n");
  }

  SysManager * mgr = SysManager::Instance();
  std::vector<std::string> hubs;
  SysManager::FindComHubPorts(hubs);
  if (hubs.empty()) {std::fprintf(stderr, "No SC4-HUB found\n"); return 1;}
  if (queue > 0 && infcSetCmdQueueLimit(0, queue) != MN_OK) {
    std::fprintf(stderr, "queue limit %d rejected\n", queue); return 1;
  }
  try {
    mgr->ComHubPort(0, hubs[0].c_str(), static_cast<netRates>(baud));
    mgr->PortsOpen(1);
  } catch (mnErr & e) {
    std::fprintf(stderr, "open failed: 0x%08x %s\n", e.ErrorCode, e.ErrorMsg); return 1;
  }
  IPort & port = mgr->Ports(0);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  if (port.OpenState() != OPENED_ONLINE || port.NodeCount() < 2) {
    std::fprintf(stderr, "port not online or <2 nodes\n"); mgr->PortsClose(); return 1;
  }
  Motor m[2] = {{&port.Nodes(0), port.Nodes(0).Info.Ex.Addr()},
                {&port.Nodes(1), port.Nodes(1).Info.Ex.Addr()}};

  auto estop_active = [&]() -> bool {
      try {
        m[1].n->Status.RT.Refresh();
        return m[1].n->Status.RT.Value().cpm.InA == 0;   // active low
      } catch (...) {return true;}                        // fail safe
    };
  auto halt_and_disable = [&](const char * why) {
      std::fprintf(stderr, "stopping: %s\n", why);
      for (auto & mm : m) {
        try {mm.n->Motion.NodeStop(STOP_TYPE_ABRUPT);} catch (...) {}
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      for (auto & mm : m) {
        try {mm.n->EnableReq(false);} catch (...) {}
      }
    };

  if (estop_active()) {std::fprintf(stderr, "E-stop input is active; not enabling\n"); mgr->PortsClose(); return 1;}

  try {
    for (auto & mm : m) {
      mm.n->Status.AlertsClear();
      mm.n->Motion.NodeStopClear();
      mm.n->EnableReq(true);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    for (auto & mm : m) {
      mm.n->VelUnit(INode::RPM);
      mm.n->AccUnit(INode::RPM_PER_SEC);
      mm.n->Motion.AccLimit = MAX_ACCEL_RPM_S;
      mm.n->Motion.VelLimit = MAX_MOTOR_RPM;
    }
  } catch (mnErr & e) {
    std::fprintf(stderr, "enable failed: 0x%08x %s\n", e.ErrorCode, e.ErrorMsg);
    halt_and_disable("enable failed"); mgr->PortsClose(); return 1;
  }

  const double start_a = m[0].n->Motion.PosnMeasured.Value();
  const double start_b = m[1].n->Motion.PosnMeasured.Value();
  auto cart_mm = [&](double pa, double pb, double & x, double & y) {
      const double la = (pa - start_a) / COUNTS_PER_REV * 2 * M_PI * R_EFF;
      const double lb = (pb - start_b) / COUNTS_PER_REV * 2 * M_PI * R_EFF;
      x = -(la + lb) / 2 * 1000.0;
      y = (lb - la) / 2 * 1000.0;
    };

  auto abs_mm = [&](double pa, double pb, double & x, double & y) {
      const double la = (pa - home_a) / COUNTS_PER_REV * 2 * M_PI * R_EFF;
      const double lb = (pb - home_b) / COUNTS_PER_REV * 2 * M_PI * R_EFF;
      x = -(la + lb) / 2 * 1000.0;
      y = (lb - la) / 2 * 1000.0;
    };
  if (need_home && !(have_home && have_expect)) {
    std::fprintf(stderr, "--profile long needs --home and --expect\n");
    halt_and_disable("no position check"); mgr->PortsClose(); return 1;
  }
  if (have_home) {
    double x0, y0;
    abs_mm(start_a, start_b, x0, y0);
    std::printf("absolute start position: x %.1f y %.1f mm\n", x0, y0);
    if (have_expect && (std::abs(x0 - expect_x) > 20 || std::abs(y0 - expect_y) > 20)) {
      std::fprintf(stderr, "cart is not at the expected (%.0f, %.0f) mm; not moving\n", expect_x, expect_y);
      halt_and_disable("position check failed"); mgr->PortsClose(); return 1;
    }
    if (x0 - limit_mm < WS_MIN_MM || x0 + limit_mm > WS_MAX_MM || y0 - limit_mm < WS_MIN_MM || y0 + limit_mm > WS_MAX_MM) {
      std::fprintf(stderr, "safety box would reach outside the workspace; not moving\n");
      halt_and_disable("workspace check failed"); mgr->PortsClose(); return 1;
    }
  }
  if (profile == "long") {
    std::printf("long profile: stroke +-%.0f mm, vmax %.0f mm/s, accel %.0f mm/s^2, %.2f s\n",
      stroke_mm, vmax_mm, accel_mm, g_profile_s);
  }
  std::printf("rate %.0f Hz, style %d, mode %s, vel every %d, vmax %.0f mm/s, limit %.0f mm, "
    "baud %d, queue %d, dedupe %.0f ms\n", rate, style, mode.c_str(), vel_every, vmax_mm, limit_mm, baud, queue, dedupe_ms);

  long cycle = 0;
  bool read_vel = true;
  // One motor's work for one cycle: read position (and velocity), then write.
  auto work = [&](Motor & mm) {
      auto t0 = clk::now();
      try {
        mm.pos_counts = mm.n->Motion.PosnMeasured.Value();
        if (read_vel) {mm.vel_rpm = mm.n->Motion.VelMeasured.Value();}
        mm.read_ok = true;
      } catch (...) {mm.read_ok = false;}
      auto t1 = clk::now();
      mgVelStyle st;
      st.styleCode = static_cast<mgVelStyles>(style);
      mm.wrote = dedupe_ms <= 0 || std::abs(mm.cmd_cps - mm.last_sent_cps) > 0.5 ||
        std::chrono::duration<double, std::milli>(t1 - mm.last_sent_t).count() >= dedupe_ms;
      if (mm.wrote) {
        mm.bufs = -1;
        mm.werr = iscForkMoveVelQueued(mm.addr, mm.cmd_cps, 0, st, &mm.bufs);
        mm.last_sent_cps = mm.cmd_cps;
        mm.last_sent_t = t1;
      } else {
        mm.werr = MN_OK;   // bufs keeps the last reported value
      }
      auto t2 = clk::now();
      mm.rd_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      mm.wr_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    };

  std::barrier go(3), done(3);
  std::atomic<bool> quit{false};
  std::vector<std::thread> workers;
  if (mode == "par") {
    for (int i = 0; i < 2; ++i) {
      workers.emplace_back([&, i] {
          while (true) {
            go.arrive_and_wait();
            if (quit) {break;}
            work(m[i]);
            done.arrive_and_wait();
          }
        });
    }
  }

  const double period = 1.0 / rate;
  const double vmax = vmax_mm / 1000.0;
  timespec next;
  clock_gettime(CLOCK_MONOTONIC, &next);
  const double t_start = now_s();
  const char * abort_reason = nullptr;
  long full_errors = 0, other_errors = 0, min_bufs = 99;

  while (true) {
    const double t = now_s() - t_start;
    if (t > (profile == "long" ? g_profile_s : 5.0)) {break;}
    if (g_stop) {abort_reason = "signal"; break;}
    const double vx = profile == "long" ? long_profile_vx(t) : profile_vx(t, vmax);
    double ra = 0, rb = 0;   // motor rad/s from CoreXY inverse (vy = 0)
    ra = (-vx) / R_EFF;
    rb = (-vx) / R_EFF;
    m[0].cmd_cps = ra / (2 * M_PI) * COUNTS_PER_REV;
    m[1].cmd_cps = rb / (2 * M_PI) * COUNTS_PER_REV;
    read_vel = (cycle % vel_every) == 0;

    auto w0 = clk::now();
    if (mode == "par") {go.arrive_and_wait(); done.arrive_and_wait();}
    else {work(m[0]); work(m[1]);}
    const double work_ms = std::chrono::duration<double, std::milli>(clk::now() - w0).count();

    double x = 0, y = 0;
    cart_mm(m[0].pos_counts, m[1].pos_counts, x, y);
    for (auto & mm : m) {
      if (mm.werr != MN_OK) {(mm.bufs == 0 ? full_errors : other_errors)++;}
      if (mm.bufs >= 0) {min_bufs = std::min<long>(min_bufs, mm.bufs);}
    }
    timespec nowts;
    clock_gettime(CLOCK_MONOTONIC, &nowts);
    const double late_ms = ((nowts.tv_sec - next.tv_sec) + (nowts.tv_nsec - next.tv_nsec) * 1e-9) * 1000.0;
    if (csv) {
      std::fprintf(csv,
        "%.6f,%ld,%.3f,%.1f,%.1f,0x%08x,0x%08x,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.0f,%.0f,%.3f,%.3f,%d,%.3f,%.3f,%d,%d\n",
        t, cycle, vx * 1000, m[0].cmd_cps, m[1].cmd_cps, (unsigned)m[0].werr, (unsigned)m[1].werr,
        (int)m[0].bufs, (int)m[1].bufs, m[0].rd_ms, m[1].rd_ms, m[0].wr_ms, m[1].wr_ms,
        work_ms, late_ms, m[0].pos_counts, m[1].pos_counts, m[0].vel_rpm, m[1].vel_rpm,
        (int)read_vel, x, y, (int)m[0].wrote, (int)m[1].wrote);
    }
    if (!m[0].read_ok || !m[1].read_ok) {abort_reason = "position read failed"; break;}
    if (std::abs(x) > limit_mm || std::abs(y) > limit_mm) {abort_reason = "left the safety box"; break;}
    if (have_home) {
      double xa, ya;
      abs_mm(m[0].pos_counts, m[1].pos_counts, xa, ya);
      if (xa < WS_MIN_MM || xa > WS_MAX_MM || ya < WS_MIN_MM || ya > WS_MAX_MM) {abort_reason = "workspace limit"; break;}
    }
    if (cycle % int(std::max(1.0, rate / 20)) == 0 && estop_active()) {abort_reason = "E-stop input"; break;}

    ++cycle;
    next.tv_nsec += static_cast<long>(period * 1e9);
    while (next.tv_nsec >= 1000000000L) {next.tv_nsec -= 1000000000L; next.tv_sec++;}
    clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, nullptr);
  }

  if (mode == "par") {quit = true; go.arrive_and_wait(); for (auto & w : workers) {w.join();}}
  // Zero velocity, let it settle, then stop and disable.
  for (auto & mm : m) {
    mgVelStyle st; st.styleCode = static_cast<mgVelStyles>(style); nodelong b;
    iscForkMoveVelQueued(mm.addr, 0.0, 0, st, &b);
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  double x = 0, y = 0;
  try {cart_mm(m[0].n->Motion.PosnMeasured.Value(), m[1].n->Motion.PosnMeasured.Value(), x, y);} catch (...) {}
  halt_and_disable(abort_reason ? abort_reason : "profile complete");
  if (csv) {std::fclose(csv);}
  mgr->PortsClose();
  std::printf("cycles %ld, write errors: buffer-full %ld, other %ld, min free buffers %ld, end offset x %.2f y %.2f mm%s%s\n",
    cycle, full_errors, other_errors, min_bufs, x, y,
    abort_reason ? ", ABORTED: " : "", abort_reason ? abort_reason : "");
  return abort_reason ? 3 : 0;
}
