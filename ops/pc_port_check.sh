#!/usr/bin/env bash
# Read-only readiness check for moving crane_ws from the Jetson (Humble, 22.04, aarch64) to a PC.
# Installs nothing and changes nothing; it only reports. Run on the PC:
#     bash pc_port_check.sh            # system checks
#     bash pc_port_check.sh --build    # also try building the Teknic Exar driver and sFoundation
#                                      # in a temp copy (needs ~/teknic/linux/Linux_Software)
set -u
BUILD=0; [ "${1:-}" = "--build" ] && BUILD=1
ok()   { printf '  \033[32mOK\033[0m    %s\n' "$*"; }
warn() { printf '  \033[33mWARN\033[0m  %s\n' "$*"; }
bad()  { printf '  \033[31mFAIL\033[0m  %s\n' "$*"; }
hdr()  { printf '\n== %s\n' "$*"; }

hdr "Platform"
. /etc/os-release 2>/dev/null
echo "  OS: ${PRETTY_NAME:-unknown}   kernel: $(uname -r)   arch: $(uname -m)"
echo "  CPU: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')"
[ "$(uname -m)" = "x86_64" ] && ok "x86_64" || warn "arch is $(uname -m)"
case "${VERSION_ID:-}" in
  26.04) ok "Ubuntu 26.04 -> ROS 2 Lyrical" ;;
  24.04) ok "Ubuntu 24.04 -> ROS 2 Jazzy" ;;
  22.04) ok "Ubuntu 22.04 -> ROS 2 Humble (same as Jetson)" ;;
  *)     warn "Ubuntu ${VERSION_ID:-?}: check which ROS 2 distro targets it" ;;
esac
grep -qw PREEMPT_RT /sys/kernel/realtime 2>/dev/null || uname -v | grep -q PREEMPT_RT \
  && ok "PREEMPT_RT kernel" || warn "not a PREEMPT_RT kernel (SCHED_FIFO still works; jitter may be higher)"

hdr "ROS 2"
if ls /opt/ros 2>/dev/null | grep -q .; then
  for d in /opt/ros/*; do ok "installed: $(basename "$d")"; done
else
  bad "no ROS 2 under /opt/ros"
fi
[ -n "${ROS_DISTRO:-}" ] && ok "sourced: $ROS_DISTRO" || warn "ROS not sourced in this shell"
for t in colcon rosdep; do command -v $t >/dev/null && ok "$t" || bad "$t missing"; done

hdr "Build tools / kernel headers"
for t in gcc g++ make cmake python3; do command -v $t >/dev/null && ok "$t $($t --version 2>&1 | head -1 | grep -oE '[0-9]+\.[0-9]+(\.[0-9]+)?' | head -1)" || bad "$t missing"; done
[ -d "/lib/modules/$(uname -r)/build" ] && ok "kernel headers for $(uname -r)" || bad "kernel headers missing (apt install linux-headers-$(uname -r)) -- needed for the Exar driver"

hdr "Python packages used by crane_ws"
for m in numpy scipy serial matplotlib pandas; do
  python3 -c "import $m; print(getattr($m,'__version__',''))" >/dev/null 2>&1 \
    && ok "$m $(python3 -c "import $m; print(getattr($m,'__version__',''))")" || bad "python3 $m missing"
done

hdr "Serial devices and drivers"
lsmod | grep -q xr_usb_serial_common && ok "xr_usb_serial_common loaded" || warn "xr_usb_serial_common not loaded (SC4-Hub needs it; see --build)"
lsmod | grep -q '^cdc_acm' && ok "cdc_acm loaded" || warn "cdc_acm not loaded"
lsmod | grep -q '^ch341' && ok "ch341 loaded (CH340 Arduinos)" || warn "ch341 not loaded (normal if no CH340 plugged in)"
ls /dev/ttyXRUSB* /dev/ttyACM* /dev/ttyUSB* 2>/dev/null | sed 's/^/  dev   /' || true
ls /dev/ttyXRUSB* >/dev/null 2>&1 && ok "SC4-Hub visible as /dev/ttyXRUSB*" || warn "no /dev/ttyXRUSB* (hub unplugged or driver missing)"
lsusb 2>/dev/null | grep -iE '2890:|1a86:|2341:|16c0:' | sed 's/^/  usb   /'

hdr "User permissions / real-time"
id -nG | grep -qw dialout && ok "in dialout group" || bad "not in dialout (sudo usermod -aG dialout $USER, then log out/in)"
r=$(ulimit -r); [ "$r" = unlimited ] || [ "${r:-0}" -ge 50 ] 2>/dev/null && ok "rtprio limit $r (launch uses chrt -f 50/45)" \
  || bad "rtprio limit $r < 50 (Jetson uses /etc/security/limits.d/99-crane-rt.conf: '$USER - rtprio 95')"
command -v chrt >/dev/null && chrt -f 50 true 2>/dev/null && ok "chrt -f 50 works" || bad "chrt -f 50 not permitted"

hdr "Workspace"
[ -d ~/crane_ws/src ] && ok "~/crane_ws/src present ($(ls ~/crane_ws/src | tr '\n' ' '))" || warn "~/crane_ws/src not copied yet"
[ -d ~/crane_ws/build ] && warn "~/crane_ws/build exists: if copied from the Jetson (aarch64), delete build/ install/ log/ before colcon build"
[ -d ~/teknic/linux/Linux_Software ] && ok "Teknic sources present" || warn "~/teknic/linux/Linux_Software not copied yet"
ls /usr/local/lib/libsFoundation20* >/dev/null 2>&1 && ok "libsFoundation20 installed in /usr/local/lib" || warn "libsFoundation20 not installed yet"

if [ $BUILD = 1 ]; then
  hdr "Trial build in a temp dir (nothing is installed)"
  T=$(mktemp -d); SRC=~/teknic/linux/Linux_Software
  if [ -d "$SRC/Teknic_SC4Hub_USB_Driver/ExarKernelDriver" ]; then
    cp -r "$SRC/Teknic_SC4Hub_USB_Driver/ExarKernelDriver" "$T/exar"
    if make -C "$T/exar" >"$T/exar.log" 2>&1; then ok "Exar driver builds for $(uname -r)"
    else bad "Exar driver does NOT build (last lines below; full log $T/exar.log)"; tail -15 "$T/exar.log" | sed 's/^/        /'; fi
  else warn "ExarKernelDriver source not found"; fi
  if [ -d "$SRC/sFoundation" ]; then
    cp -r "$SRC/sFoundation" "$T/sfnd"
    if make -C "$T/sfnd/sFoundation" -j"$(nproc)" >"$T/sfnd.log" 2>&1; then ok "sFoundation builds"
    else bad "sFoundation does NOT build (last lines below; full log $T/sfnd.log)"; tail -15 "$T/sfnd.log" | sed 's/^/        /'; fi
  else warn "sFoundation source not found"; fi
  echo "  temp dir kept for inspection: $T"
fi
echo
