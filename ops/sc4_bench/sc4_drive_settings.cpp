// sc4_drive_settings: READ-ONLY report of the ClearPath-SC drive settings that
// ClearView stores (the parts that matter for command timing), plus a full
// ClearView config backup (.mtr) per drive.  Never enables or moves a motor
// and never writes a drive parameter.
//
// Build (PC):
//   g++ -O2 -std=c++20 -I$HOME/teknic/linux/Linux_Software/sFoundation/inc/inc-pub \
//       sc4_drive_settings.cpp -o sc4_drive_settings -L/usr/local/lib -lsFoundation20 -lpthread
// Run (mission planner closed, so the hub is free):
//   ./sc4_drive_settings [out_dir]        default out_dir = ./drive_config
#include "pubSysCls.h"

#include <cstdio>
#include <ctime>
#include <functional>
#include <string>
#include <vector>
#include <sys/stat.h>

using namespace sFnd;

static void row(const char * name, const std::function<double()> & f, const char * unit,
                const char * note = "")
{
  try {
    std::printf("  %-26s %14.4f %-10s %s\n", name, f(), unit, note);
  } catch (mnErr & e) {
    std::printf("  %-26s %14s %-10s (read failed 0x%08x)\n", name, "-", unit, e.ErrorCode);
  }
}

int main(int argc, char ** argv)
{
  const std::string out = argc > 1 ? argv[1] : "drive_config";
  mkdir(out.c_str(), 0755);

  SysManager * mgr = SysManager::Instance();
  std::vector<std::string> hubs;
  SysManager::FindComHubPorts(hubs);
  if (hubs.empty()) {std::fprintf(stderr, "no SC4-Hub found\n"); return 1;}
  try {
    mgr->ComHubPort(0, hubs[0].c_str(), MN_BAUD_24X);  // 230400, the documented rate
    mgr->PortsOpen(1);
  } catch (mnErr & e) {
    std::fprintf(stderr, "open failed: 0x%08x %s (is the mission planner still running?)\n",
                 e.ErrorCode, e.ErrorMsg);
    return 1;
  }
  IPort & port = mgr->Ports(0);
  std::printf("hub %s, %d nodes\n", hubs[0].c_str(), port.NodeCount());

  char stamp[32];
  std::time_t now = std::time(nullptr);
  std::strftime(stamp, sizeof stamp, "%Y%m%d_%H%M%S", std::localtime(&now));

  for (unsigned i = 0; i < port.NodeCount(); ++i) {
    INode & n = port.Nodes(i);
    // Report in the drive's own units so nothing depends on the controller's
    // unit settings: counts, counts/s (velocity), counts/s^2 (acceleration).
    try {
      n.VelUnit(INode::COUNTS_PER_SEC);
      n.AccUnit(INode::COUNTS_PER_SEC2);
    } catch (mnErr &) {}
    const char * fw = "?";
    try {fw = n.Info.FirmwareVersion.Value();} catch (mnErr &) {}
    unsigned sn = 0;
    try {sn = n.Info.SerialNumber.Value();} catch (mnErr &) {}
    std::printf("\nnode %u (motor %c): serial %u, firmware %s, enabled=%d\n",
                i, i == 0 ? 'A' : 'B', sn, fw, (int)n.EnableReq());

    std::printf(" command shaping\n");
    row("RAS (JrkLimit register)", [&] {return (double)n.Motion.JrkLimit.Value();}, "code",
        "ClearView 'RAS' selection");
    row("RAS added delay", [&] {return n.Motion.JrkLimitDelay.Value();}, "ms",
        "delay the drive adds to every command");
    row("AccLimit", [&] {return n.Motion.AccLimit.Value();}, "cnt/s^2", "(controller sets at enable)");
    row("VelLimit", [&] {return n.Motion.VelLimit.Value();}, "cnt/s", "(controller sets at enable)");
    row("NodeStopDecelLim", [&] {return n.Motion.NodeStopDecelLim.Value();}, "cnt/s^2");
    row("DwellMs", [&] {return (double)n.Motion.DwellMs.Value();}, "ms");
    std::printf(" limits\n");
    row("TrqGlobal", [&] {return n.Limits.TrqGlobal.Value();}, "% peak");
    row("MotorSpeedLimit", [&] {return n.Limits.MotorSpeedLimit.Value();}, "cnt/s");
    row("PosnTrackingLimit", [&] {return (double)n.Limits.PosnTrackingLimit.Value();}, "counts",
        "following-error shutdown");
    row("PositioningResolution", [&] {return (double)n.Info.PositioningResolution.Value();},
        "cnt/rev");
    std::printf(" network / setup\n");
    row("DelayToDisableMsecs", [&] {return n.Setup.DelayToDisableMsecs.Value();}, "ms");
    std::printf(" live (idle)\n");
    row("PosnTracking", [&] {return n.Motion.PosnTracking.Value();}, "counts");
    row("Temperature", [&] {return n.Status.Temperature.Value();}, "degC");
    row("RMSlevel", [&] {return n.Status.RMSlevel.Value();}, "%");

    const std::string file = out + "/node" + std::to_string(i) + "_sn" + std::to_string(sn) +
                             "_" + stamp + ".mtr";
    try {
      n.Setup.ConfigSave(file.c_str());
      std::printf(" ClearView config saved: %s\n", file.c_str());
    } catch (mnErr & e) {
      std::printf(" ClearView config save failed: 0x%08x %s\n", e.ErrorCode, e.ErrorMsg);
    }
  }
  mgr->PortsClose();
  return 0;
}
