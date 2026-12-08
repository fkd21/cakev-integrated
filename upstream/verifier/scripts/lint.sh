#!/usr/bin/env bash
# Style checks for the workspace's own files (third_party/ excluded).
#   - ruff: Python lint + format (config in pyproject.toml, line length 110)
#   - ShellCheck: shell lint (-x -P SCRIPTDIR: follow `source .../env.sh` relative to each script)
#   - shfmt: shell format (-i 2 -ci -ln bash: 2-space indent, indented case labels, bash dialect)
# Usage: scripts/lint.sh [--fix]
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

bin="$VENV/bin"
cd "$WS" || exit 1
shell_files=(scripts/*.sh)
shfmt_flags=(-i 2 -ci -ln bash)
status=0

if [[ "${1:-}" == "--fix" ]]; then
  "$bin/ruff" check --fix . || status=1
  "$bin/ruff" format . || status=1
  "$bin/shfmt" "${shfmt_flags[@]}" -w "${shell_files[@]}" || status=1
else
  "$bin/ruff" check . || status=1
  "$bin/ruff" format --check . || status=1
  "$bin/shfmt" "${shfmt_flags[@]}" -d "${shell_files[@]}" || status=1
fi
"$bin/shellcheck" -x -P SCRIPTDIR "${shell_files[@]}" || status=1

((status == 0)) && echo "lint: OK"
exit "$status"
