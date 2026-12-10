// Probe: do ClearPath velocity moves with very small targets ever finish?
//
// On 2026-12-10 the dashboard shapes filled a drive's 16-move queue while the
// drive reported MoveDone=0 and InMotion=0. Every failing shape started with
// one motor commanded below about 1 count/s. This sends one velocity move at a
// time to each motor and records whether, and how fast, it reports done; then
// it sends the same value 6 more times to see whether the queue drains.
//
// Motion is tiny: at most 20 counts/s for under a second per step (well under
// 1 mm at the cart). It stops and disables both motors at the end, on any
// error, if the E-stop input trips, and on Ctrl+C.
//
// Build (PC):
//   g++ -O2 -std=c++20 -I$HOME/teknic/linux/Linux_Software/sFoundation/inc/inc-pub \
//     sc4_small_vel_probe.cpp -o sc4_small_vel_probe -L/usr/local/lib -lsFoundation20 -lpthread
// Run (mission planner closed, cart anywhere, payload hanging still):
//   ./sc4_small_vel_probe [baud]
#include "pubSysCls.h"
#include "lnkAccessAPI.h"
#include "pubCpmAPI.h"
#include "pubIscAPI.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <string>
#include <vector>

using namespace sFnd;
using clk = std::chrono::steady_clock;

static std::atomic<bool> g_stop{false};
static void on_sigint(int) {g_stop = true;}

int main(int argc, char ** argv)
{
  const int baud = argc > 1 ? std::atoi(argv[1]) : 230400;
  std::signal(SIGINT, on_sigint);

  SysManager * mgr = SysManager::Instance();
  std::vector<std::string> hubs;
  SysManager::FindComHubPorts(hubs);
  if (hubs.empty()) {std::fprintf(stderr, "No SC4-HUB found\n"); return 1;}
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
  INode * n[2] = {&port.Nodes(0), &port.Nodes(1)};
  const multiaddr addr[2] = {n[0]->Info.Ex.Addr(), n[1]->Info.Ex.Addr()};

  auto estop_active = [&]() -> bool {
      try {
        n[1]->Status.RT.Refresh();
        return n[1]->Status.RT.Value().cpm.InA == 0;   // active low
      } catch (...) {return true;}
    };
  auto finish = [&](const char * why, int rc) {
      std::fprintf(stderr, "stopping: %s\n", why);
      for (auto * nn : n) {try {nn->Motion.NodeStop(STOP_TYPE_ABRUPT);} catch (...) {}}
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      for (auto * nn : n) {try {nn->EnableReq(false);} catch (...) {}}
      mgr->PortsClose();
      return rc;
    };

  if (estop_active()) {std::fprintf(stderr, "E-stop input is active; not enabling\n"); mgr->PortsClose(); return 1;}
  try {
    for (auto * nn : n) {
      nn->Status.AlertsClear();
      nn->Motion.NodeStopClear();
      nn->EnableReq(true);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    for (auto * nn : n) {
      nn->VelUnit(INode::RPM);
      nn->AccUnit(INode::RPM_PER_SEC);
      nn->Motion.AccLimit = 100000;
      nn->Motion.VelLimit = 2800;
    }
  } catch (mnErr & e) {
    std::fprintf(stderr, "enable failed: 0x%08x %s\n", e.ErrorCode, e.ErrorMsg);
    return finish("enable failed", 1);
  }

  mgVelStyle style;
  style.styleCode = MG_MOVE_VEL_STYLE;
  auto flush = [&]() {
      for (auto * nn : n) nn->Motion.NodeStop(STOP_TYPE_RAMP_AT_DECEL);
      std::this_thread::sleep_for(std::chrono::milliseconds(150));
      for (auto * nn : n) {
        nn->Status.RT.Refresh();
        if (nn->Status.RT.Value().cpm.MotionBlocked) nn->Motion.NodeStopClear();
      }
    };
  auto status = [&](int i, int & done, int & inmotion) {
      n[i]->Status.RT.Refresh();
      const auto & c = n[i]->Status.RT.Value().cpm;
      done = c.MoveDone; inmotion = c.InMotion;
    };

  // Mode 1 (default): single small values. Mode 2 ("drain"): for each speed,
  // write it 8 times 5 ms apart (a 200 Hz loop) and record the free-buffer
  // count after each write, alternating direction so the cart returns.
  const bool drain = argc > 2 && std::string(argv[2]) == "drain";
  // Mode 5 ("profile [deadband_cps]"): two runs back to back of a smooth
  // velocity profile like the dashboard's shapes (1 Hz sine, 100 cps peak,
  // 0.5 s (1-cos) ramp in and out, 2.5 s long), streamed at 200 Hz to one
  // motor, 0.5 s apart, no flush in between. Speeds below the deadband are
  // sent as zero. Reports the lowest free-buffer count and FULL count per run.
  if (argc > 2 && std::string(argv[2]) == "profile") {
    const double db = argc > 3 ? std::atof(argv[3]) : 0.0;
    std::printf("motor,deadband_cps,run,min_bufs,full_count,writes,zero_done_ms,moved_counts\n");
    for (int i = 0; i < 2 && !g_stop; ++i) {
      try {
        flush();
        for (int run = 1; run <= 2 && !g_stop; ++run) {
          if (estop_active()) return finish("E-stop input active", 1);
          const double p0 = n[i]->Motion.PosnMeasured.Value();
          int minb = 99, full = 0, writes = 0;
          double last = 1e9;
          const auto t0 = clk::now();
          for (int k = 0; k <= 500 && !g_stop; ++k) {
            const double t = k * 0.005, T = 2.5, R = 0.5;
            double env = 1.0;
            if (t < R) env = 0.5 * (1 - std::cos(M_PI * t / R));
            else if (t > T - R) env = 0.5 * (1 - std::cos(M_PI * (T - t) / R));
            double v = 100.0 * std::sin(2 * M_PI * 1.0 * t) * env;
            if (k == 500) v = 0.0;
            if (std::abs(v) < db) v = 0.0;
            if (std::abs(v - last) >= 0.5) {          // controller write-on-change
              nodelong b = -1;
              cnErrCode e = iscForkMoveVelQueued(addr[i], v, 0, style, &b);
              writes++;
              if (e == MN_OK) {minb = std::min<int>(minb, b); last = v;} else full++;
            }
            std::this_thread::sleep_until(t0 + std::chrono::microseconds((k + 1) * 5000));
          }
          const auto tz = clk::now();
          double dz = -1;
          while (std::chrono::duration<double, std::milli>(clk::now() - tz).count() < 500) {
            int done = 0, inm = 0; status(i, done, inm);
            if (done) {dz = std::chrono::duration<double, std::milli>(clk::now() - tz).count(); break;}
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
          }
          const double p1 = n[i]->Motion.PosnMeasured.Value();
          std::printf("%c,%.0f,%d,%d,%d,%d,%.1f,%.0f\n", i == 0 ? 'A' : 'B', db, run, minb, full,
            writes, dz, p1 - p0);
          std::fflush(stdout);
          std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
      } catch (mnErr & e) {
        std::fprintf(stderr, "error: 0x%08x %s\n", e.ErrorCode, e.ErrorMsg);
        return finish("sFoundation error", 1);
      }
    }
    try {flush();} catch (...) {}
    return finish(g_stop ? "Ctrl+C" : "done", 0);
  }
  // Mode 3 ("hold"): write v once, hold for H ms (no polling), then write v
  // 6 more times 5 ms apart; free buffers after each. Mode 4 ("ramp"): a
  // profile-like start, |v| growing from 0.2 cps by 25% per 5 ms write.
  if (argc > 2 && (std::string(argv[2]) == "hold" || std::string(argv[2]) == "ramp")) {
    const bool ramp = std::string(argv[2]) == "ramp";
    const bool poll_status = argc > 3 && std::string(argv[3]) == "poll";
    std::printf("motor,case,bufs_after_each_write,zero_done_ms,moved_counts\n");
    const double holds[] = {0, 20, 50, 100, 200, 400};
    const double rvals[] = {20.0, 400.0};
    for (int i = 0; i < 2 && !g_stop; ++i) {
      int sign = 1;
      const int ncases = ramp ? 2 : 12;
      for (int c = 0; c < ncases && !g_stop; ++c) {
        if (estop_active()) return finish("E-stop input active", 1);
        try {
          flush();
          const double p0 = n[i]->Motion.PosnMeasured.Value();
          std::string trace, label;
          auto wr = [&](double v) {
              nodelong b = -1;
              cnErrCode e = iscForkMoveVelQueued(addr[i], v, 0, style, &b);
              trace += (trace.empty() ? "" : " ") + (e == MN_OK ? std::to_string(b) : std::string("FULL"));
            };
          if (ramp) {
            double v = 0.2 * sign; label = c == 0 ? "ramp_from_0.2" : "ramp_from_0.2_b";
            for (int k = 0; k < 30; ++k) {wr(v); v *= 1.25; std::this_thread::sleep_for(std::chrono::milliseconds(5));}
          } else {
            const double v = sign * rvals[c / 6]; const double h = holds[c % 6];
            char buf[64]; std::snprintf(buf, sizeof buf, "v%.0f_hold%.0fms", v, h); label = buf;
            wr(v);
            if (poll_status) {
              const auto th = clk::now();
              while (std::chrono::duration<double, std::milli>(clk::now() - th).count() < h) {
                int d = 0, im = 0; status(i, d, im);
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
              }
            } else {
              std::this_thread::sleep_for(std::chrono::microseconds(static_cast<long>(h * 1000)));
            }
            for (int k = 0; k < 6; ++k) {wr(v); std::this_thread::sleep_for(std::chrono::milliseconds(5));}
          }
          sign = -sign;
          nodelong b0 = -1;
          iscForkMoveVelQueued(addr[i], 0.0, 0, style, &b0);
          const auto t0 = clk::now();
          double dz = -1;
          while (std::chrono::duration<double, std::milli>(clk::now() - t0).count() < 1500) {
            int done = 0, inm = 0; status(i, done, inm);
            if (done) {dz = std::chrono::duration<double, std::milli>(clk::now() - t0).count(); break;}
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
          }
          const double p1 = n[i]->Motion.PosnMeasured.Value();
          std::printf("%c,%s,%s,%.1f,%.0f\n", i == 0 ? 'A' : 'B', label.c_str(), trace.c_str(), dz, p1 - p0);
          std::fflush(stdout);
        } catch (mnErr & e) {
          std::fprintf(stderr, "error: 0x%08x %s\n", e.ErrorCode, e.ErrorMsg);
          return finish("sFoundation error", 1);
        }
      }
    }
    try {flush();} catch (...) {}
    return finish(g_stop ? "Ctrl+C" : "done", 0);
  }
  if (drain) {
    const double speeds[] = {5, 20, 50, 100, 200, 400, 800, 1600};
    std::printf("motor,target_cps,bufs_after_each_write,zero_done_ms,moved_counts\n");
    for (int i = 0; i < 2 && !g_stop; ++i) {
      int sign = 1;
      for (double sp : speeds) {
        if (g_stop) break;
        if (estop_active()) return finish("E-stop input active", 1);
        try {
          flush();
          const double v = sign * sp; sign = -sign;
          const double p0 = n[i]->Motion.PosnMeasured.Value();
          std::string trace;
          for (int k = 0; k < 8; ++k) {
            nodelong b = -1;
            cnErrCode e = iscForkMoveVelQueued(addr[i], v, 0, style, &b);
            trace += (k ? " " : "") + (e == MN_OK ? std::to_string(b) : std::string("FULL"));
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
          }
          nodelong b0 = -1;
          iscForkMoveVelQueued(addr[i], 0.0, 0, style, &b0);
          const auto t0 = clk::now();
          double dz = -1;
          while (std::chrono::duration<double, std::milli>(clk::now() - t0).count() < 600) {
            int done = 0, inm = 0; status(i, done, inm);
            if (done) {dz = std::chrono::duration<double, std::milli>(clk::now() - t0).count(); break;}
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
          }
          const double p1 = n[i]->Motion.PosnMeasured.Value();
          std::printf("%c,%.0f,%s,%.1f,%.0f\n", i == 0 ? 'A' : 'B', v, trace.c_str(), dz, p1 - p0);
          std::fflush(stdout);
        } catch (mnErr & e) {
          std::fprintf(stderr, "error: 0x%08x %s\n", e.ErrorCode, e.ErrorMsg);
          return finish("sFoundation error", 1);
        }
      }
    }
    try {flush();} catch (...) {}
    return finish(g_stop ? "Ctrl+C" : "done", 0);
  }

  const double values[] = {0.1, 0.3, 0.6, 1.0, 2.0, 5.0, 20.0, -0.3, -1.0, -5.0};
  std::printf("motor,target_cps,err,bufs_after_1,done_after_ms,bufs_after_7,done_after_7_ms,"
              "zero_done_ms,moved_counts\n");
  for (int i = 0; i < 2 && !g_stop; ++i) {
    for (double v : values) {
      if (g_stop) break;
      if (estop_active()) return finish("E-stop input active", 1);
      try {
        flush();
        const double p0 = n[i]->Motion.PosnMeasured.Value();
        nodelong bufs1 = -1, bufs7 = -1, b0 = -1;
        cnErrCode err = iscForkMoveVelQueued(addr[i], v, 0, style, &bufs1);
        // How long until this single move reports done (max 400 ms)?
        auto wait_done = [&](double limit_ms) {
            const auto t0 = clk::now();
            int done = 0, inm = 0;
            while (true) {
              status(i, done, inm);
              const double ms = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
              if (done) return ms;
              if (ms > limit_ms) return -1.0;
              std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
          };
        const double d1 = wait_done(400);
        // Six more writes of the same value, 5 ms apart, as a 200 Hz loop would.
        for (int k = 0; k < 6; ++k) {
          iscForkMoveVelQueued(addr[i], v, 0, style, &bufs7);
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        const double d7 = wait_done(400);
        iscForkMoveVelQueued(addr[i], 0.0, 0, style, &b0);
        const double dz = wait_done(400);
        const double p1 = n[i]->Motion.PosnMeasured.Value();
        std::printf("%c,%.2f,0x%x,%ld,%.1f,%ld,%.1f,%.1f,%.0f\n", i == 0 ? 'A' : 'B', v,
          static_cast<unsigned>(err), static_cast<long>(bufs1), d1, static_cast<long>(bufs7),
          d7, dz, p1 - p0);
        std::fflush(stdout);
      } catch (mnErr & e) {
        std::fprintf(stderr, "error: 0x%08x %s\n", e.ErrorCode, e.ErrorMsg);
        return finish("sFoundation error", 1);
      }
    }
  }
  try {flush();} catch (...) {}
  return finish(g_stop ? "Ctrl+C" : "done", 0);
}
