// List the SC4-Hub ports that sFoundation finds, and nothing else.
//
// SysManager::FindComHubPorts only lists /dev/ttyXRUSB* on Linux. This program
// never calls PortsOpen, so no port is opened and no node is touched or enabled.
// Built and run by ops/pc_hw_check.sh; it also proves libsFoundation20 links
// and loads from the system library path.
#include <cstdio>
#include <string>
#include <vector>

#include "pubSysCls.h"

int main()
{
  std::vector<std::string> ports;
  try {
    sFnd::SysManager::FindComHubPorts(ports);
  } catch (const sFnd::mnErr & e) {
    std::printf("sFoundation error 0x%08x: %s\n", static_cast<unsigned>(e.ErrorCode), e.ErrorMsg);
    return 2;
  }
  std::printf("sFoundation found %zu SC hub port(s)\n", ports.size());
  for (const auto & p : ports) {
    std::printf("  %s\n", p.c_str());
  }
  return ports.empty() ? 1 : 0;
}
