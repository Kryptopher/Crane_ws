#!/usr/bin/env bash
# Read-only hardware check for the crane on the lab PC (task 4 in ops/PC_HANDOFF.md).
# Run it in a terminal set up with `crane`:
#     bash ops/pc_hw_check.sh
# It checks the SC4-Hub (/dev/ttyXRUSB*, bound to cdc_xr_usb_serial), whether sFoundation finds
# the hub, and whether the payload encoder streams lines for 2 s. It never opens the hub port,
# never calls PortsOpen, never enables a node and never commands motion. It only reads the
# encoder (opening that port resets the Arduino Mega, which is harmless).
# The exit status is the number of failed checks.
set -u
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ok()   { printf '  \033[32mOK\033[0m    %s\n' "$*"; }
warn() { printf '  \033[33mWARN\033[0m  %s\n' "$*"; }
bad()  { printf '  \033[31mFAIL\033[0m  %s\n' "$*"; FAILS=$((FAILS + 1)); }
hdr()  { printf '\n== %s\n' "$*"; }
FAILS=0

hdr "Terminal"
[ "${ACTIVE_WS:-}" = crane ] && ok "crane terminal" || warn "not a crane terminal (run \`crane\` first)"
[ "${ROS_DOMAIN_ID:-0}" = 42 ] && ok "ROS_DOMAIN_ID=42" || warn "ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-unset}, the crane uses 42"
id -nG | tr ' ' '\n' | grep -qx dialout && ok "user $(id -un) is in dialout" \
  || warn "user $(id -un) is not in dialout (serial access then relies on the udev rule's MODE)"

hdr "USB devices"
lsusb -d 2890:0213 >/dev/null 2>&1 && ok "SC4-Hub on USB: $(lsusb -d 2890:0213 | head -1)" \
  || bad "SC4-Hub (2890:0213) not on USB: plug in the hub's USB cable and power the hub"
lsusb -d 2341:0042 >/dev/null 2>&1 && ok "encoder Mega on USB: $(lsusb -d 2341:0042 | head -1)" \
  || bad "encoder Arduino Mega (2341:0042) not on USB: plug in the encoder"

hdr "SC4-Hub serial port"
if lsmod | grep -q '^xr_usb_serial_common'; then ok "xr_usb_serial_common loaded"
else bad "xr_usb_serial_common not loaded (check dkms status and mokutil --sb-state)"; fi
HUBS=$(ls /dev/ttyXRUSB* 2>/dev/null)
if [ -z "$HUBS" ]; then
  bad "no /dev/ttyXRUSB*: the hub is unplugged, or another driver (cdc_acm) took it"
  for t in /sys/class/tty/ttyACM*; do
    [ -e "$t" ] || continue
    vid=$(cat "$t/device/../idVendor" 2>/dev/null)
    [ "$vid" = 2890 ] && bad "  the hub is /dev/$(basename "$t") on cdc_acm: the udev rule did not hand it to cdc_xr_usb_serial"
  done
else
  for d in $HUBS; do
    drv=$(basename "$(readlink -f "/sys/class/tty/$(basename "$d")/device/driver")" 2>/dev/null)
    if [ "$drv" = cdc_xr_usb_serial ]; then ok "$d bound to cdc_xr_usb_serial"
    else bad "$d bound to '${drv:-nothing}', expected cdc_xr_usb_serial"; fi
    [ -r "$d" ] && [ -w "$d" ] && ok "$d is readable and writable ($(stat -c '%A %G' "$d"))" \
      || bad "$d not read/writable by $(id -un) ($(stat -c '%A %U:%G' "$d"))"
  done
fi

hdr "sFoundation hub discovery (lists ports only; nothing is opened)"
INC="$HOME/teknic/linux/Linux_Software/sFoundation/inc/inc-pub"
BIN="$WS/build/pc_hw_check/find_hubs"
if ! ldconfig -p | grep -q 'libsFoundation20\.so'; then
  bad "libsFoundation20 not in ldconfig (run ops/pc_setup_root.sh)"
elif [ ! -f "$INC/pubSysCls.h" ]; then
  bad "sFoundation headers not found at $INC"
else
  mkdir -p "$(dirname "$BIN")"
  if [ ! -x "$BIN" ] || [ "$WS/ops/hw_check/find_hubs.cpp" -nt "$BIN" ]; then
    g++ -std=c++17 -O1 -I"$INC" "$WS/ops/hw_check/find_hubs.cpp" -lsFoundation20 -o "$BIN" 2>"$BIN.log" \
      || { bad "could not build find_hubs (see $BIN.log)"; BIN=""; }
  fi
  if [ -n "$BIN" ]; then
    out=$("$BIN" 2>&1); rc=$?
    echo "$out" | sed 's/^/        /'
    case $rc in
      0) ok "sFoundation sees the hub" ;;
      1) bad "sFoundation found no SC hub port" ;;
      *) bad "find_hubs failed (exit $rc)" ;;
    esac
  fi
fi

hdr "Payload encoder"
YAML="$WS/src/gantry_control/gantry_control/config/encoder_serial.yaml"
python3 - "$YAML" <<'EOF'
import os, sys, time
import yaml

def out(tag, msg):
    colors = {'OK': 32, 'WARN': 33, 'FAIL': 31}
    print(f'  \033[{colors[tag]}m{tag}\033[0m{" " * (6 - len(tag))}{msg}')

def find(d, key):
    if isinstance(d, dict):
        for k, v in d.items():
            if k == key:
                return v
            r = find(v, key)
            if r is not None:
                return r
    return None

cfg = yaml.safe_load(open(sys.argv[1]))
port, baud = find(cfg, 'serial_port'), int(find(cfg, 'baud') or 500000)
print(f'        config: {port} @ {baud}')
if not port or not os.path.exists(port):
    byid = sorted(os.listdir('/dev/serial/by-id')) if os.path.isdir('/dev/serial/by-id') else []
    out('FAIL', f'{port} does not exist; /dev/serial/by-id has: {byid or "nothing"}')
    sys.exit(1)
real = os.path.realpath(port)
out('OK', f'{port} -> {real}')

users = []
for pid in filter(str.isdigit, os.listdir('/proc')):
    try:
        for fd in os.listdir(f'/proc/{pid}/fd'):
            if os.path.realpath(f'/proc/{pid}/fd/{fd}') == real:
                users.append(open(f'/proc/{pid}/comm').read().strip() + f' ({pid})')
                break
    except OSError:
        pass
if users:
    out('WARN', f'{real} is already open by {", ".join(users)}; not reading it (stop the encoder node first)')
    sys.exit(0)

import serial
try:
    with serial.Serial(port, baud, timeout=0.2) as s:
        time.sleep(0.1)
        s.reset_input_buffer()
        t_end, lines, first = time.monotonic() + 2.0, 0, []
        while time.monotonic() < t_end:
            raw = s.readline()
            if raw.endswith(b'\n'):
                lines += 1
                if len(first) < 2:
                    first.append(raw.decode('ascii', 'replace').strip()[:100])
except serial.SerialException as e:
    out('FAIL', f'could not open {port}: {e}')
    sys.exit(1)
for f in first:
    print(f'        {f}')
if lines:
    out('OK', f'{lines} lines in 2 s ({lines / 2:.0f} Hz)')
else:
    out('FAIL', 'no lines in 2 s (wrong baud, firmware not running, or the Mega is still resetting)')
    sys.exit(1)
EOF
[ $? -eq 0 ] || FAILS=$((FAILS + 1))

hdr "Summary"
[ "$FAILS" -eq 0 ] && ok "all checks passed" || printf '  \033[31mFAIL\033[0m  %s\n' "$FAILS check(s) failed"
exit "$FAILS"
