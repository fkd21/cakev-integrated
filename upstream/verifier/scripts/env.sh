# shellcheck shell=bash
# Environment for working in this repo: `source scripts/env.sh` (setup.sh and lint.sh source it too).
#
# - Prepends the repo's tools to PATH: the venv, cargo, the local m4, and CUDA 12.8 (ahead of the
#   older /usr/bin/nvcc). Safe to source repeatedly.
# - Points the linker at the no-sudo libz3 installed by setup.sh.
# - Defines the repo root ($WS) from this file's location, so the repo can live anywhere.
# - Sends everything generated into build/ (untracked).

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WS

# prepend VAR DIR: put DIR first in the colon-separated VAR unless it is already there
prepend() {
  local current="${!1:-}" # empty when unset (works under `set -u`)
  case ":$current:" in
    *":$2:"*) ;;
    *) export "$1=$2${current:+:$current}" ;;
  esac
}

# Volta builds on /mnt/* are slow, so keep the cargo target dir in the Linux home.
export CARGO_TARGET_DIR="$HOME/.cache/volta-target"
export VOLTA="$CARGO_TARGET_DIR/release/volta"
export VOLTA_BENCH="$CARGO_TARGET_DIR/release/volta-bench"
export VOLTA_SRC="$WS/third_party/volta" # lets cakev report the exact Volta commit
export CAKE_IR_SRC="$WS/third_party/cake-ir"

# Untracked outputs, all under build/.
export BUILD="$WS/build"
export VENV="$BUILD/.venv"
export GEN="$BUILD/gen"     # generated .cu / .ptx
export OUT="$BUILD/results" # experiment results
export LOGS="$BUILD/logs"   # Volta run logs
mkdir -p "$GEN" "$OUT" "$LOGS"

# Tools, last prepended = first on PATH.
prepend PATH /usr/local/cuda-12.8/bin
prepend PATH "$HOME/.local/m4root/usr/bin"
prepend PATH "$HOME/.cargo/bin"
prepend PATH "$VENV/bin" # python, pytest, ruff, cake-ir (exists after scripts/setup.sh)
prepend LIBRARY_PATH "$HOME/.local/z3root/usr/lib/x86_64-linux-gnu"
prepend LD_LIBRARY_PATH "$HOME/.local/z3root/usr/lib/x86_64-linux-gnu"
