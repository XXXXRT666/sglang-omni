#!/usr/bin/env bash
# collect_linux.sh DIR: copies the libraries that the programs in DIR load, but the C library and the NVIDIA driver, into DIR and makes everything look for them there
set -euo pipefail
cd "$1"
for round in 1 2 3; do
  for file in $(find . -maxdepth 1 -type f \( -name '*.so*' -o -perm -u+x \)); do
    ldd "$file" | awk '/=> \//{print $1, $3} /not found/{print $1, "missing"}' | while read -r name path; do
      case "$name" in libc.so.*|libm.so.*|libmvec.so.*|libdl.so.*|librt.so.*|libpthread.so.*|libresolv.so.*|libutil.so.*|ld-linux*|libcuda.so.*|libnvidia*) continue;; esac
      [[ "$path" == missing ]] && { [[ -e "$name" ]] || echo "missing: $name for $file"; continue; }
      [[ -e "$name" ]] || cp -L "$path" "$name"
    done
  done
done
for file in $(find . -maxdepth 1 -type f \( -name '*.so*' -o -perm -u+x \)); do chmod u+w "$file"; patchelf --set-rpath '$ORIGIN' "$file"; done
for file in $(find . -maxdepth 1 -type f -perm -u+x ! -name '*.so*'); do echo "== $file"; env -u LD_LIBRARY_PATH ldd "$file"; done
ls -la; du -sh .
