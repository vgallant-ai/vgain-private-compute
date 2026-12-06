#!/bin/bash
# Attach the Modelwrap disks and the software disk read-only at fixed loop
# numbers, so the local PersistentVolumes can name them. Run at boot by
# vpc-model-loops.service.
# Each disk is checked again inside every enclave by dm-verity against the
# root hash in its measured policy; read-only here is defence in depth.
#   /dev/loop60  main   /srv/vpc/models/main.mpk
#   /dev/loop61  draft  /srv/vpc/models/draft.mpk
#   /dev/loop62  main   /srv/vpc/models/q4main.mpk  (Qwen4-35B-A3B, from vpc-2026.12.05-1)
#   /dev/loop63  sw     /srv/vpc/software/vpc-2026.12.06-1.img  (image/build-software.sh, from vpc-2026.12.06-1)
# Loops 60 and 61 hold the Qwen3.8 disks of earlier releases, so a slot can
# still roll back to one of them.
set -euo pipefail
attach() { # number file
  local dev=/dev/loop$1
  python3 -I -c 'import fcntl,os,sys
fd=os.open("/dev/loop-control",os.O_RDWR)
try: fcntl.ioctl(fd,0x4C80,int(sys.argv[1]))   # LOOP_CTL_ADD
except OSError as e:
    if e.errno!=17: raise                      # EEXIST: already there
' "$1"
  local cur; cur=$(losetup -n -O BACK-FILE "$dev" 2>/dev/null || true)
  if [ "$cur" = "$2" ]; then echo "$dev already -> $2"; return; fi
  [ -z "$cur" ] || { echo "$dev is busy with $cur"; exit 1; }
  losetup -r "$dev" "$2"
  echo "$dev -> $2 (read-only $(cat /sys/block/loop$1/ro))"
}
attach 60 /srv/vpc/models/main.mpk
attach 61 /srv/vpc/models/draft.mpk
attach 62 /srv/vpc/models/q4main.mpk
attach 63 /srv/vpc/software/vpc-2026.12.06-1.img
