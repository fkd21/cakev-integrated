"""Colab helpers for durable command logs and pilot evidence, without credentials."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid


class EvidenceRun:
    def __init__(self, root="results/evidence"):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.path = Path(root) / (stamp + "-" + uuid.uuid4().hex[:8])
        self.path.mkdir(parents=True, exist_ok=False)
        self._sequence = 0
        print("Evidence directory:", self.path.resolve())

    def run(self, label, command, *, check=True):
        """Stream combined stdout/stderr while retaining every byte on disk."""
        self._sequence += 1
        stem = self.path / f"{self._sequence:02d}-{label}"
        meta = {"argv": list(command), "cwd": str(Path.cwd()),
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "status": "running"}
        meta_path = stem.with_suffix(".json")
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        started = time.monotonic()
        try:
            with stem.with_suffix(".log").open("wb") as log:
                with subprocess.Popen(command, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, bufsize=0) as proc:
                    while chunk := proc.stdout.read(4096):
                        log.write(chunk)
                        log.flush()
                        print(chunk.decode("utf-8", errors="replace"), end="", flush=True)
                    code = proc.wait()
            meta.update(returncode=code, status="passed" if code == 0 else "failed")
        except BaseException as exc:
            meta.update(status="failed", error=repr(exc))
            raise
        finally:
            meta["elapsed_s"] = time.monotonic() - started
            meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if check and code:
            raise subprocess.CalledProcessError(code, command)
        return code

    def environment(self):
        for label, command in [
            ("gpu", ["nvidia-smi"]), ("cuda", ["nvcc", "--version"]),
            ("python", [sys.executable, "--version"]),
            ("rust", [str(Path.home()/".cargo/bin/rustc"), "--version"]),
            ("cargo", [str(Path.home()/".cargo/bin/cargo"), "--version"]),
            ("packages", [sys.executable, "-m", "pip", "list", "--format=json"]),
            ("cake-ir-commit", ["git", "-C", "third_party/cake-ir", "rev-parse", "HEAD"]),
            ("volta-commit", ["git", "-C", "third_party/volta", "rev-parse", "HEAD"]),
        ]:
            try:
                self.run(label, command, check=False)
            except OSError:
                pass  # The failed command and error remain in its metadata.


def validate_pilot(root):
    """Verify the expected six completed arms and paired candidate streams."""
    root = Path(root)
    summaries = json.loads((root/"summary.json").read_text())
    assert len(summaries) == 6, f"Expected 6 summaries, found {len(summaries)}"
    counts = {}
    for kernel in ("f32_add", "f32_mul"):
        streams = []
        for arm in "ABC":
            name = f"{kernel}-{arm}-seed0"
            folder = root/name
            rows = [json.loads(line) for line in (folder/"candidates.jsonl").read_text().splitlines() if line.strip()]
            summary = json.loads((folder/"summary.json").read_text())
            assert len(rows) == summary["budget"] == 63, f"Incomplete arm: {name}"
            assert [row["iteration"] for row in rows] == list(range(63)), name
            streams.append([row["candidate"] for row in rows])
            counts[name] = len(rows)
        assert streams[0] == streams[1] == streams[2], f"Unpaired stream: {kernel}"
    (root/"completeness.json").write_text(json.dumps({"complete": True, "candidates": sum(counts.values()), "arms": counts}, indent=2), encoding="utf-8")
    print("Pilot completeness:", sum(counts.values()), "candidate records across", len(counts), "arms")


def write_manifest(root="results"):
    root = Path(root)
    manifest = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(root.rglob("*")) if p.is_file() and p != root/"SHA256.json"}
    (root/"SHA256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
