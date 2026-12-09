#!/usr/bin/env bash
# One-time system setup for running crane_ws on the lab PC (Ubuntu 26.04, ROS 2 Lyrical).
# Run once:  sudo bash ~/crane_ws/ops/pc_setup_root.sh
# Safe to re-run. It does not touch ~/lsms_ws, and it leaves cdc_acm working for every
# device except the Teknic hub.
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }

U=${SUDO_USER:-lsms}
H=$(getent passwd "$U" | cut -d: -f6)
TEK="$H/teknic/linux/Linux_Software"
PATCH="$H/crane_ws/ops/exar_k7.patch"
step() { printf '\n== %s\n' "$*"; }

step "apt packages: pandas (analysis scripts), dkms (rebuilds the Exar driver on kernel updates)"
apt-get install -y python3-pandas dkms

step "Teknic sFoundation -> /usr/local/lib"
make -C "$TEK/sFoundation/sFoundation" -j"$(nproc)" >/dev/null
install -m 755 "$TEK/sFoundation/sFoundation/libsFoundation20.so" /usr/local/lib/
ln -sf libsFoundation20.so /usr/local/lib/libsFoundation20.so.1
ldconfig
ldconfig -p | grep -q libsFoundation20 && echo "installed"

step "Exar SC4-Hub driver via DKMS (patched for kernel 7.x)"
NAME=xr_usb_serial_common VER=1.0-crane
SRC=/usr/src/$NAME-$VER
if ! dkms status -m $NAME -v $VER | grep -q installed; then
  rm -rf "$SRC"; mkdir -p "$SRC"
  cp "$TEK/Teknic_SC4Hub_USB_Driver/ExarKernelDriver/"*.{c,h} "$TEK/Teknic_SC4Hub_USB_Driver/ExarKernelDriver/Makefile" "$SRC/"
  patch -d "$SRC" xr_usb_serial_common.c < "$PATCH"
  cat > "$SRC/dkms.conf" <<EOF
PACKAGE_NAME="$NAME"
PACKAGE_VERSION="$VER"
BUILT_MODULE_NAME[0]="$NAME"
DEST_MODULE_LOCATION[0]="/updates/dkms"
MAKE[0]="make -C \${kernel_source_dir} M=\${dkms_tree}/\${PACKAGE_NAME}/\${PACKAGE_VERSION}/build modules"
CLEAN="make -C \${kernel_source_dir} M=\${dkms_tree}/\${PACKAGE_NAME}/\${PACKAGE_VERSION}/build clean"
AUTOINSTALL="yes"
EOF
  dkms add -m $NAME -v $VER 2>/dev/null || true
  dkms build -m $NAME -v $VER
  dkms install -m $NAME -v $VER
fi
dkms status -m $NAME
echo $NAME > /etc/modules-load.d/crane-xr-usb-serial.conf

step "udev: hand the hub (2890:0213) from cdc_acm to the Exar driver; ModemManager ignores it"
cat > /etc/udev/rules.d/99-crane-teknic-hub.rules <<'EOF'
# Teknic SC4-Hub. It reports itself as a CDC-ACM device, so cdc_acm may claim it first.
# Move only this device to the Exar driver; cdc_acm keeps working for everything else.
ACTION=="add", SUBSYSTEM=="usb", ATTRS{idVendor}=="2890", ATTRS{idProduct}=="0213", ENV{ID_MM_DEVICE_IGNORE}="1"
ACTION=="bind", SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_interface", DRIVER=="cdc_acm", ATTRS{idVendor}=="2890", ATTRS{idProduct}=="0213", \
  RUN+="/bin/sh -c 'echo -n %k > /sys/bus/usb/drivers/cdc_acm/unbind; echo -n %k > /sys/bus/usb/drivers/cdc_xr_usb_serial/bind'"
EOF
udevadm control --reload-rules

step "Secure Boot"
if mokutil --sb-state 2>/dev/null | grep -q "SecureBoot enabled"; then
  KEY=""
  for k in /var/lib/shim-signed/mok/MOK.der /var/lib/dkms/mok.pub; do [ -f "$k" ] && { KEY=$k; break; }; done
  [ -n "$KEY" ] || { echo "no DKMS signing key found; check 'dkms install' output above"; exit 1; }
  echo "DKMS signing key: $KEY"
  if mokutil --test-key "$KEY" 2>/dev/null | grep -q "already enrolled"; then
    echo "DKMS signing key already enrolled"
  else
    echo "Secure Boot is on, so the kernel only loads the Exar driver once the DKMS signing key is enrolled."
    echo "Choose a one-time password now; you type it again once, at the blue MOK screen after reboot:"
    echo "  Enroll MOK -> Continue -> Yes -> password -> Reboot"
    mokutil --import "$KEY"
    echo ">>> Reboot the PC with someone at the screen to finish."
  fi
fi

step "Load the driver now (fails until the MOK key is enrolled, if Secure Boot is on)"
modprobe $NAME && echo "loaded" || echo "not loaded yet"
echo; echo "Done."
