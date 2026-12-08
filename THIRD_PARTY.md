# Upstream projects and attribution

CAKE-V is a course project by Kaidi Fu, Lusen Zhao and Yuchen Zhao. This file
records upstream attribution; it does not assign a new license to the combined
project or replace any upstream license.

## Compiler and verifier dependencies

| Component | Pinned revision | Upstream license |
|---|---|---|
| [cake-ir](https://github.com/huangzhilin-hzl/cake-ir) | `b0fc98aeff065e464e958c475fa607bdd8e3c686` | Apache-2.0 |
| [Volta](https://github.com/willtunnels/volta) | `c09155917ae45137c5535f4649982b8e51947e28` | MIT |

The pins are in `pyproject.toml` and `tools/setup_linux.sh`. Setup obtains the
upstream repositories, including their license files, under `third_party/`.
Those downloaded trees and built binaries are excluded from this source
repository. `cake-ir` is an independent community implementation inspired by
CAKE, not the official CAKE implementation.

When redistributing upstream code or binaries, retain the applicable upstream
license and copyright notices. For Apache-2.0 material, also preserve applicable
NOTICE material and identify modifications as required by that license. The
upstream license texts are the authority:
[cake-ir LICENSE](https://github.com/huangzhilin-hzl/cake-ir/blob/b0fc98aeff065e464e958c475fa607bdd8e3c686/LICENSE),
[Volta LICENSE](https://github.com/willtunnels/volta/blob/c09155917ae45137c5535f4649982b8e51947e28/LICENSE).

## Original team integration

`SOURCES.json` records the original compiler, verifier and agent commits.
The integration retained team tests, scripts and documentation in `upstream/`,
and renamed the verifier/agent Python packages to `cakev_verify` and
`cakev_agent` to avoid collisions. The named original checkout paths are
provenance, not external folders needed to run this repository. No separate
license grant for that team material is inferred from its inclusion here.

## Paper tooling

`final_report/CAKEV-Reference-Format.bst` derives from ACM's public-domain
`ACM-Reference-Format.bst` 2.2 (acmart 2.19), by Nelson H. F. Beebe, Boris
Veytsman and Gerald Murray. Its original public-domain declaration is retained.
The local header records the upstream SHA256 and the single punctuation change
for titles ending in a question mark or exclamation mark. The `acmart` LaTeX
class is supplied by the user's TeX distribution and retains its own license.

Other installed dependencies, including PyTorch, NumPy, Matplotlib, pytest,
MCP and Codex CLI, retain their respective licenses and terms. They are not
relicensed by this attribution document.
