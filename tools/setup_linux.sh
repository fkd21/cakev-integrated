#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party
checkout() {
  local directory=$1 url=$2 commit=$3
  if [[ ! -d "$directory/.git" ]]; then git clone "$url" "$directory"; fi
  git -C "$directory" fetch origin "$commit"
  git -C "$directory" checkout --detach "$commit"
}
checkout third_party/cake-ir https://github.com/huangzhilin-hzl/cake-ir b0fc98aeff065e464e958c475fa607bdd8e3c686
checkout third_party/volta https://github.com/willtunnels/volta c09155917ae45137c5535f4649982b8e51947e28
python -m pip install -e third_party/cake-ir
python -m pip install --no-deps -e .
python -m pip install pytest 'mcp>=2.3' matplotlib
python -c 'import torch; assert torch.cuda.is_available(), "Select a GPU runtime first"'
if ! command -v cargo >/dev/null; then
  echo 'Rust cargo is required to build Volta. Install Rust, then rerun.' >&2; exit 1
fi
export CARGO_TARGET_DIR="$PWD/build/volta"
(cd third_party/volta && cargo build --release --locked)
export VOLTA="$CARGO_TARGET_DIR/release/volta"
"$VOLTA" --version
printf 'export VOLTA="%s"\nexport VOLTA_SRC="%s"\n' "$VOLTA" "$PWD/third_party/volta" > env.sh
echo 'Setup complete. Run: source env.sh'
