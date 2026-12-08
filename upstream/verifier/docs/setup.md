# Environment and setup notes

How the development environment was set up and why `scripts/setup.sh` and `scripts/env.sh` look
the way they do. Everything runs in WSL (Ubuntu); the repo itself can live anywhere.

## Machine (development box)

| Item | Value |
|---|---|
| WSL | Ubuntu 24.04.1 LTS, WSL2 kernel 6.18.58.1 |
| CPU / RAM | 8 vCPU / 7 GiB, no swap |
| GPU | NVIDIA GeForce RTX 3050 Laptop, 4 GiB, sm_86 |
| Driver | Windows 591.44 (WSL nvidia-smi 590.44.01), max CUDA 13.1 |

## Toolchain

| Tool | Version | Notes |
|---|---|---|
| rustc / cargo | 1.97.0 | rustup |
| nvcc | 12.8.93, `/usr/local/cuda-12.8/bin` | `/usr/bin/nvcc` is the older Ubuntu 12.0 package; `env.sh` puts 12.8 first |
| Python | 3.12.3 | venv at `build/.venv`, pinned tools in the `dev` extra of `pyproject.toml` |
| m4 | 1.4.19 | needed by the `gmp-mpfr-sys` build script |
| libz3 | 4.8.12 | Volta links `-lz3` unconditionally (also at runtime) |

Without a sudo password, `setup.sh` installs m4 and libz3 by unpacking the Ubuntu packages into
`~/.local/m4root` and `~/.local/z3root` (`apt-get download` + `dpkg-deb -x`). With sudo,
`sudo apt-get install -y m4 libz3-dev` does the same and `setup.sh` then skips that stage.

## What `scripts/env.sh` sets

- Prepends the venv, cargo, the local m4 and CUDA 12.8 to PATH (idempotent, so re-sourcing is
  harmless).
- `LIBRARY_PATH` / `LD_LIBRARY_PATH` for the local libz3.
- `CARGO_TARGET_DIR=~/.cache/volta-target`: building on `/mnt/d` is slow.
- `$VOLTA`, `$VOLTA_SRC`, `$CAKE_IR_SRC`, and the `build/` subfolders (`$GEN`, `$OUT`, `$LOGS`).
## Building Volta

Two failures on the way, both fixed by the local packages above:
1. `configure: error: No usable m4 in $PATH` (gmp-mpfr-sys).
2. `rust-lld: error: unable to find library -lz3`.

Smoke test (the last stage of `setup.sh`):

```text
$ $VOLTA compare Red-1.ptx Red-2.ptx --kernel1 _Z17reduce1024_1blockPKiPi --kernel2 _Z7reduce2PiS_ -b 128 \
    --array "in:0x10000:4:128:in" --array "out:0x20000:4:1:out" \
    --param ptr:in --param ptr:out --check-array out --no-profile
Exec: 0.003s  instructions: 23555  block syncs: 1024  warp syncs: 0
VC check: 0.000s (decision procedure 0.000s)  elements: 1
EQUIVALENT
```

Volta's own reduction suite also passes: `volta-bench --iterations 1 category reduction` reports 7/7
(4 equivalent pairs, 3 racy kernels detected). cake-ir's own test suite passes 30/30.

## Pitfalls

- By default WSL appends the Windows PATH (MinGW, Strawberry Perl, a Windows CUDA, ...), which
  confuses native builds. Turn it off in `/etc/wsl.conf` and restart the distro
  (`wsl --terminate Ubuntu`):

  ```ini
  [interop]
  appendWindowsPath = false
  ```

- From PowerShell, `wsl -- bash -c '...$VAR...'` has `$` expanded by PowerShell before WSL sees
  it. Put commands in a script file instead.
- Volta writes a `volta-logs/` directory into the current directory unless given `--no-log-file`
  or `--log-dir` (cakev passes `--no-log-file`).
