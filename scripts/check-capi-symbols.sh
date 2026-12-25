#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
target_dir="${CARGO_TARGET_DIR:-${root}/target}"

cargo build --manifest-path "${root}/Cargo.toml" --lib \
  --no-default-features --features capi

# Cargo places the cdylib under the target when CARGO_BUILD_TARGET is set.
build_target="${CARGO_BUILD_TARGET:-}"
build_target="${build_target#"${build_target%%[![:space:]]*}"}"
build_target="${build_target%"${build_target##*[![:space:]]}"}"
profile_dir="${target_dir}/debug"
if [ -n "${build_target}" ]; then
  case "${build_target}" in
    *.json)
      stem="${build_target##*/}"
      stem="${stem%.json}"
      profile_dir="${target_dir}/${stem}/debug"
      ;;
    *)
      profile_dir="${target_dir}/${build_target}/debug"
      ;;
  esac
fi

case "$(uname -s)" in
  Darwin)
    library="${profile_dir}/libminimage.dylib"
    # Apple nm rejects a long option and lists defined globals with -gU.
    symbols="$(nm -gU "${library}" | awk '{print $NF}' | sed 's/^_//')"
    ;;
  Linux)
    library="${profile_dir}/libminimage.so"
    # Keep the long option. Do not pass -U on this host.
    symbols="$(nm -g --defined-only "${library}" | awk '{print $NF}')"
    ;;
  *)
    echo "unsupported platform for C ABI symbol check: $(uname -s)" >&2
    exit 1
    ;;
esac
printf '%s\n' "${symbols}" | awk '/^minimage_/ { print }'

if printf '%s\n' "${symbols}" | awk '/^mi_/ { found = 1 } END { exit !found }'; then
  echo "unexpected unprefixed C ABI symbol:" >&2
  printf '%s\n' "${symbols}" | awk '/^mi_/ { print }' >&2
  exit 1
fi
