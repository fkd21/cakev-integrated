#!/usr/bin/env bash
# One-shot setup for a fresh clone (WSL Ubuntu; needs rustup, CUDA 12.8 and python3-venv).
# Idempotent: each stage is skipped or is a no-op when it is already done. Afterwards:
#   source scripts/env.sh && pytest
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$WS"

# --- Stage 1: third-party submodules (Volta, cake-ir) ---
if [[ ! -f "$VOLTA_SRC/Cargo.toml" || ! -f "$CAKE_IR_SRC/pyproject.toml" ]]; then
  git submodule update --init
fi

# --- Stage 2: Volta's native build deps (m4, libz3) without sudo, unless installed system-wide ---
# The Ubuntu .debs are fetched with `apt-get download` and unpacked into ~/.local/<name>root,
# which env.sh puts on PATH / LIBRARY_PATH.
unpack_debs() { # unpack_debs ROOT PACKAGE...
  local root=$1
  shift
  mkdir -p "$root" "$HOME/.local/pkgs"
  for pkg in "$@"; do
    (cd "$HOME/.local/pkgs" && { compgen -G "${pkg}_*.deb" >/dev/null || apt-get download "$pkg"; })
    local debs=("$HOME/.local/pkgs/${pkg}"_*.deb)
    dpkg-deb -x "${debs[0]}" "$root"
  done
}
command -v m4 >/dev/null || unpack_debs "$HOME/.local/m4root" m4
if ! ldconfig -p | grep -q 'libz3\.so ' && [[ ! -e "$HOME/.local/z3root/usr/lib/x86_64-linux-gnu/libz3.so" ]]; then
  unpack_debs "$HOME/.local/z3root" libz3-dev libz3-4
fi

# --- Stage 3: Python venv with dev tools, cake-ir and cakev (editable); redone when deps change ---
stamp="$VENV/.setup-stamp"
[[ -x "$VENV/bin/python" ]] || python3 -m venv "$VENV"
if [[ ! -f "$stamp" || "$WS/pyproject.toml" -nt "$stamp" ]]; then
  "$VENV/bin/python" -m pip install -q -e "${CAKE_IR_SRC}[dev]" -e "${WS}[dev]"
  touch "$stamp"
fi

# --- Stage 4: Volta release build (cargo is a no-op when up to date; debug builds are ~20x slower) ---
(cd "$VOLTA_SRC" && cargo build --release --quiet)

# --- Stage 5: sanity check on Volta's own reduction kernels (expected EQUIVALENT) ---
kernels="$VOLTA_SRC/crates/volta_bench/kernels/01_reduction"
"$VOLTA" --no-log-file compare "$kernels/Red-1.ptx" "$kernels/Red-2.ptx" \
  --kernel1 _Z17reduce1024_1blockPKiPi --kernel2 _Z7reduce2PiS_ -b 128 \
  --array "in:0x10000:4:128:in" --array "out:0x20000:4:1:out" \
  --param ptr:in --param ptr:out --check-array out --no-profile | tail -1
echo "setup: OK (next: source scripts/env.sh && pytest)"
