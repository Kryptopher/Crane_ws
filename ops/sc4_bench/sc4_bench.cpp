// SC4-HUB transaction benchmark (read-only: never enables or moves the motors).
//
// Measures how long the motor reads of one control cycle take, and whether
// issuing them from several threads at once overlaps them on the network
// (sFoundation allows several commands in flight; the default limit is 3).
//
// Build:  g++ -std=c++20 -O2 -I$HOME/teknic/linux/Linux_Software/sFoundation/inc/inc-pub
//             sc4_bench.cpp -o sc4_bench -lsFoundation20 -lpthread
// Run (the crane stack must be stopped; the hub can only be opened once):
//         ./sc4_bench [baud=230400] [cycles=2000] [csv_out|-] [cmd_queue_limit, 1-14]
//
// Modes per cycle:
//   seq2  : PosA, PosB                          (one thread, as the controller does now)
//   seq4  : PosA, PosB, VelA, VelB              (one thread; the controller's every-2nd-cycle case)
//   par2  : PosA || PosB                        (two threads)
//   par4p : (PosA, VelA) || (PosB, VelB)        (two threads, one per motor)
//   par4  : PosA || PosB || VelA || VelB        (four threads)
#include "pubSysCls.h"
#include "lnkAccessAPI.h"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <thread>
#include <vector>

using clk = std::chrono::steady_clock;
using namespace sFnd;

static double ms(clk::time_point a, clk::time_point b)
{
  return std::chrono::duration<double, std::milli>(b - a).count();
}

struct Stats
{
  std::string name;
  std::vector<double> t;
  int errors = 0;
};

static void report(Stats & s, FILE * csv)
{
  std::vector<double> v = s.t;
  std::sort(v.begin(), v.end());
  auto q = [&](double p) {return v.empty() ? 0.0 : v[std::min(v.size() - 1, size_t(p * v.size()))];};
  double mean = 0;
  for (double x : v) {mean += x;}
  mean /= v.empty() ? 1 : v.size();
  std::printf("%-6s n=%5zu  mean %6.3f  median %6.3f  p95 %6.3f  p99 %6.3f  max %7.3f ms  errors %d\n",
    s.name.c_str(), v.size(), mean, q(0.5), q(0.95), q(0.99), v.empty() ? 0.0 : v.back(), s.errors);
  if (csv) {
    for (size_t i = 0; i < s.t.size(); ++i) {std::fprintf(csv, "%s,%zu,%.4f\n", s.name.c_str(), i, s.t[i]);}
  }
}

int main(int argc, char ** argv)
{
  const int baud = argc > 1 ? std::atoi(argv[1]) : 230400;
  const int cycles = argc > 2 ? std::atoi(argv[2]) : 2000;
  FILE * csv = argc > 3 && std::string(argv[3]) != "-" ? std::fopen(argv[3], "w") : nullptr;
  const int queue_limit = argc > 4 ? std::atoi(argv[4]) : 0;  // 0 = sFoundation default (3)
  if (csv) {std::fprintf(csv, "mode,cycle,ms\n");}

  SysManager * mgr = SysManager::Instance();
  std::vector<std::string> hubs;
  SysManager::FindComHubPorts(hubs);
  if (hubs.empty()) {std::fprintf(stderr, "No SC4-HUB found\n"); return 1;}
  std::printf("SC4-HUB %s at %d baud, %d cycles per mode, queue limit %s (read-only)\n",
    hubs[0].c_str(), baud, cycles, queue_limit ? std::to_string(queue_limit).c_str() : "default");
  if (queue_limit > 0) {
    // Set before PortsOpen, so no running network has to be restarted.
    cnErrCode e = infcSetCmdQueueLimit(0, queue_limit);
    if (e != MN_OK) {std::fprintf(stderr, "infcSetCmdQueueLimit(%d) failed: 0x%08x\n", queue_limit, e); return 1;}
  }
  try {
    mgr->ComHubPort(0, hubs[0].c_str(), static_cast<netRates>(baud));
    mgr->PortsOpen(1);
  } catch (mnErr & e) {
    std::fprintf(stderr, "open failed: 0x%08x %s\n", e.ErrorCode, e.ErrorMsg);
    return 1;
  }
  IPort & port = mgr->Ports(0);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  if (port.OpenState() != OPENED_ONLINE || port.NodeCount() < 2) {
    std::fprintf(stderr, "port not online or <2 nodes (%d)\n", port.NodeCount());
    mgr->PortsClose();
    return 1;
  }
  INode & a = port.Nodes(0);
  INode & b = port.Nodes(1);
  std::printf("nodes: A S/N %u enabled=%d, B S/N %u enabled=%d\n",
    a.Info.SerialNumber.Value(), (int)a.EnableReq(), b.Info.SerialNumber.Value(), (int)b.EnableReq());

  std::atomic<int> errs{0};
  auto rd = [&](std::function<double()> f) {
      try {volatile double v = f(); (void)v;} catch (mnErr &) {errs++;}
    };
  auto posA = [&] {rd([&] {return a.Motion.PosnMeasured.Value();});};
  auto posB = [&] {rd([&] {return b.Motion.PosnMeasured.Value();});};
  auto velA = [&] {rd([&] {return a.Motion.VelMeasured.Value();});};
  auto velB = [&] {rd([&] {return b.Motion.VelMeasured.Value();});};

  // Persistent workers released together each cycle.
  auto run_parallel = [&](const char * name, std::vector<std::function<void()>> jobs) {
      Stats s{name};
      const int n = static_cast<int>(jobs.size());
      std::barrier start(n + 1), done(n + 1);
      std::atomic<bool> quit{false};
      std::vector<std::thread> th;
      for (int i = 0; i < n; ++i) {
        th.emplace_back([&, i] {
            while (true) {
              start.arrive_and_wait();
              if (quit) {break;}
              jobs[i]();
              done.arrive_and_wait();
            }
          });
      }
      errs = 0;
      for (int c = 0; c < cycles; ++c) {
        auto t0 = clk::now();
        start.arrive_and_wait();
        done.arrive_and_wait();
        s.t.push_back(ms(t0, clk::now()));
        std::this_thread::sleep_for(std::chrono::microseconds(500));
      }
      quit = true;
      start.arrive_and_wait();
      for (auto & t : th) {t.join();}
      s.errors = errs;
      report(s, csv);
    };
  auto run_seq = [&](const char * name, std::vector<std::function<void()>> jobs) {
      Stats s{name};
      errs = 0;
      for (int c = 0; c < cycles; ++c) {
        auto t0 = clk::now();
        for (auto & j : jobs) {j();}
        s.t.push_back(ms(t0, clk::now()));
        std::this_thread::sleep_for(std::chrono::microseconds(500));
      }
      s.errors = errs;
      report(s, csv);
    };

  // Single-transaction time, for the wire-vs-latency split.
  run_seq("one", {posA});
  run_seq("seq2", {posA, posB});
  run_seq("seq4", {posA, posB, velA, velB});
  run_parallel("par2", {posA, posB});
  run_parallel("par4p", {[&] {posA(); velA();}, [&] {posB(); velB();}});
  run_parallel("par4", {posA, posB, velA, velB});

  mgr->PortsClose();
  if (csv) {std::fclose(csv);}
  return 0;
}
