#!/bin/bash
# Match build.sh on Sacramento. Existing checkpoint binaries stay untouched.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out="$here/../../raw/workloads/micro"
mkdir -p "$out"
flags="-O2 -march=x86-64 -mtune=generic -fno-tree-vectorize -Wall -Wextra"
for name in spmv stencil stream_mix; do
  if [ -e "$out/$name" ] || [ -L "$out/$name" ]; then
    printf 'Keeping existing %s\n' "$out/$name"
    continue
  fi
  TMPDIR="$out" /usr/bin/gcc $flags -o "$out/$name" "$here/$name.c"
  printf 'Built %s\n' "$out/$name"
done
