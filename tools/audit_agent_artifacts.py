"""Read-only verification of saved agent GPU/Volta artifacts, including relocated archives."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def candidate_identity(candidate, target):
    """Recompute identity independently of the compiler and its label catalog."""
    rewrites = candidate["rewrites"]
    local = candidate.get("local_repair")
    if local is not None:
        if not isinstance(local, dict) or set(local) != {"cut", "offset", "guard"}:
            raise ValueError("invalid local parameter schema")
        if any(type(local[name]) is not int or local[name] not in (63, 64, 65) for name in ("cut", "offset")):
            raise ValueError("invalid local cut/offset")
        if local["guard"] not in ("lt", "le"):
            raise ValueError("invalid local guard")
        if candidate["schedule"] != {"threads": 128, "vector_width": 1} or rewrites != []:
            raise ValueError("local candidate changed its fixed schedule or used a legacy rewrite")
        if candidate["kernel"] not in ("f32_add", "f32_mul"):
            raise ValueError("unexpected local workload")
        rewrites = ["cakev.local-repair/v1:cut=%d:offset=%d:guard=%s" % (local["cut"], local["offset"], local["guard"])]
    payload = dict(kernel=candidate["kernel"], schedule=candidate["schedule"], rewrites=rewrites, target=target)
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]
    return digest, rewrites


def check_export_artifacts(run, exported, check, label, *, local=None, identity_tags=None, compare_snapshot=True):
    """Inspect saved source even when numerical failure prevents a verifier call."""
    paths = {kind: relocated(run, exported["files"][kind]) for kind in ("ir", "cuda", "ptx")}
    root = paths["ptx"].parent
    check(all(path.parent == root for path in paths.values()), label + ": export paths disagree")
    check(all((root / name).is_file() for name in ("kernel.ptx", "kernel.cu", "ir.json", "export.json")), label + ": missing export artifacts")
    metadata = read(root / "export.json")
    if compare_snapshot:
        check(metadata == exported, label + ": export metadata differs from candidate ledger")
    ptx = paths["ptx"].read_text(encoding="utf-8")
    check(bool(re.search(r"\.entry\s+" + re.escape(exported["kernel_symbol"]) + r"\s*\(", ptx)), label + ": PTX entry absent from raw file")
    check(bool(re.search(r"\.target\s+" + re.escape(exported["target"]) + r"(?:\s|,|$)", ptx)), label + ": PTX target differs from export")
    if local is None:
        check(exported.get("local_repair") is None, label + ": unexpected local template")
        return metadata
    check(exported.get("local_repair") == local, label + ": exported local parameters differ from candidate")
    ir = read(paths["ir"])
    cake_metadata = ir["metadata"]["cakev"]
    check(cake_metadata["rewrites"] == identity_tags and cake_metadata["schedule"] == {"threads": 128, "vector_width": 1}, label + ": local IR identity differs from candidate")
    check(ir["block_dim"] == [128, 1, 1], label + ": local IR block dimensions")
    check(all(parameter["type"]["shape"] == [127] and parameter["type"]["dtype"] == "f32" for parameter in ir["parameters"]), label + ": local IR shape/type")
    kind = "add" if exported["kernel"] == "f32_add" else "mul"
    check(len(ir["body"]) == 1 and ir["body"][0]["opcode"] == "elementwise"
          and ir["body"][0]["attrs"]["kind"] == kind and ir["body"][0]["attrs"]["vector_width"] == 1,
          label + ": local IR operation")
    source = paths["cuda"].read_text(encoding="utf-8")
    check("constexpr int64_t numel = 127LL;" in source and "int64_t numel) {" not in source,
          label + ": local static shape specialization")
    check(bool(re.search(r"__global__\s+void\s+" + re.escape(exported["kernel_symbol"]) + r"\s*\(", source)), label + ": CUDA entry differs from export")
    cut, offset = local["cut"], local["offset"]
    comparison, operation = ("<" if local["guard"] == "lt" else "<="), ("+" if kind == "add" else "*")
    expected = [
        "if (index < %d) Out[index] = X[index] %s Y[index];" % (cut, operation),
        "if (index < %d && index + %d %s numel) Out[index + %d] = X[index + %d] %s Y[index + %d];" % (cut, offset, comparison, offset, offset, operation, offset),
    ]
    store_lines = [line.strip() for line in source.splitlines() if re.search(r"\bOut\[[^\]]+\]\s*=", line)]
    check(store_lines == expected, label + ": local CUDA stores differ from candidate parameters")
    check(identity_tags[0] in source, label + ": local CUDA metadata tag missing")
    return metadata


def relocated(run, original):
    """Resolve a recorded runtime path inside this downloaded run only."""
    text = str(original).replace("\\", "/")
    if "/private/" in text:
        relative = "private/" + text.rsplit("/private/", 1)[1]
    elif text.startswith("private/"):
        relative = text
    else:
        raise ValueError("path does not identify a private run artifact: " + text)
    parts = PurePosixPath(relative).parts
    target = run.joinpath(*parts)
    if ".." in parts or not target.resolve().is_relative_to(run.resolve()):
        raise ValueError("artifact path escapes run directory")
    return target


def volta_arguments(job):
    a = job["annotations"]
    dims = lambda value: ",".join(map(str, value))
    command = ["--no-log-file", "compare", job["reference_ptx"], job["candidate_ptx"],
               "--kernel1", job["reference_entry"], "--kernel2", job["candidate_entry"],
               "-b", dims(a["reference_block_dim"]), "-g", "1,1,1",
               "--block2", dims(a["block_dim"]), "--grid2", "1,1,1", "--no-profile"]
    base = 0x100000
    for parameter in a["ptx_parameters"]:
        length = math.prod(parameter["shape"])
        kind = "in" if parameter["role"] == "input" else "out"
        command += ["--array", f"{parameter['name']}:{base:#x}:4:{length}:{kind}"]
        base = ((base + 4 * length) // 0x10000 + 2) * 0x10000
    for parameter in sorted(a["ptx_parameters"], key=lambda value: value["ptx_param_index"]):
        command += ["--param", "ptr:" + parameter["name"]]
    for output in a["outputs"]:
        command += ["--check-array", output]
    return command + ["--verify-numeric"]


def audit_run(run):
    errors, warnings = [], []
    counts = Counter()
    result = dict(run=str(run), candidates=0, real_verifier_calls=0, ptx_census_rejections=0,
                  errors=errors, warnings=warnings)

    def check(ok, message):
        if not ok:
            errors.append(message)

    def process(directory, label, adapter=False):
        meta = read(directory / "process.json")
        check(all((directory / name).is_file() for name in ("stdout.log", "stderr.log")), label + ": missing raw streams")
        check(meta["state"] == "finished" and not meta["timed_out"] and not meta["error"], label + ": subprocess failed or timed out")
        check(type(meta["returncode"]) is int and meta["returncode"] >= 0, label + ": missing exit code or signal termination")
        if adapter:
            check(meta["returncode"] == 0, label + ": adapter exit failure")
        check(bool(meta["command"]) and isinstance(meta["command"], list), label + ": missing command")
        return meta

    try:
        config = read(run / "run.json")
        kernel, target = config["workload"], config["target"]
        result.update(workload=kernel, arm=config["arm"], target=target)
        rows = [json.loads(line) for line in (run / "private/candidates.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        result["candidates"] = len(rows)
        check(bool(rows), "empty candidate ledger")
        for row in rows:
            label = str(row.get("iteration", "?"))
            try:
                candidate, exported = row["candidate"], row["export"]
                expected_id, identity_tags = candidate_identity(candidate, target)
                local = candidate.get("local_repair")
                if config.get("profile") == "local_repair":
                    check(local is not None, label + ": local profile candidate is missing its parameters")
                check(row["candidate_id"] == expected_id == exported["candidate_id"], label + ": candidate provenance hash")
                check(candidate["kernel"] == exported["kernel"] == kernel and exported["target"] == target, label + ": kernel/target provenance")
                check(exported["schedule"] == candidate["schedule"] and exported["rewrites"] == candidate["rewrites"], label + ": exported proposal differs from candidate")
                numeric = row.get("numeric") or {}
                check(exported["ok"] and not numeric.get("error"), label + ": export/GPU execution error")
                if exported["ok"]:
                    check_export_artifacts(run, exported, check, label + " candidate", local=local, identity_tags=identity_tags)
                if numeric:
                    check(numeric["checked"] == 127, label + ": numerical shape")
                verifier = row.get("verifier") or {}
                verdict = verifier.get("verdict", "not_run")
                counts[verdict] += 1
                check(verdict not in ("error", "timeout", "unknown"), label + ": unresolved verifier failure: " + verdict)
                check(not numeric.get("passed") or bool(verifier), label + ": missing verification after numerical pass")
                if not verifier:
                    continue
                if verifier["verifier"] == "ptx-census":
                    result["ptx_census_rejections"] += 1
                    check(verdict == "unsupported" and not verifier.get("log_dir"), label + ": invalid PTX prefilter record")
                    continue  # No external adapter or Volta process was invoked.
                check(verifier["verifier"] == "volta", label + ": unexpected verifier implementation")
                if verifier["verifier"] != "volta":
                    continue
                result["real_verifier_calls"] += 1
                directory = run / "private/build/export" / kernel / row["candidate_id"] / "verification" / PurePosixPath(verifier["log_dir"].replace("\\", "/")).name
                check(directory == relocated(run, verifier["log_dir"]), label + ": verifier evidence path")
                job = read(directory / "job.json")
                annotations = job["annotations"]
                threads, width = candidate["schedule"]["threads"], candidate["schedule"]["vector_width"]
                tile = threads * width
                reference_width = next(w for w in (1, 2, 4) if tile % w == 0 and tile // w <= 1024)
                check(job["candidate_id"] == row["candidate_id"] and job["kernel"] == kernel and job["candidate_rewrites"] == candidate["rewrites"], label + ": job provenance")
                check(job["candidate_entry"] == exported["kernel_symbol"] and job["candidate_ptx"] == exported["files"]["ptx"], label + ": candidate PTX/entry")
                check(annotations["grid_dim"] == [1, 1, 1] and annotations["ctas_to_check"] == [0], label + ": single-CTA coverage")
                check(annotations["block_dim"] == [threads, 1, 1] and annotations["reference_block_dim"] == [tile // reference_width, 1, 1], label + ": launch dimensions")
                parameters = annotations["ptx_parameters"]
                check([(p["name"], p["role"], p["ptx_param_index"]) for p in parameters] == [("X", "input", 0), ("Y", "input", 1), ("Out", "output", 2)], label + ": parameter binding")
                check(all(p["dtype"] == "f32" and p["shape"] == [127] for p in parameters) and annotations["outputs"] == ["Out"], label + ": formal shape/type")
                for role in ("candidate", "reference"):
                    ptx = relocated(run, job[role + "_ptx"])
                    check(all((ptx.parent / filename).is_file() for filename in ("kernel.ptx", "kernel.cu", "ir.json", "export.json")), label + ": missing " + role + " export artifacts")
                    meta = read(ptx.parent / "export.json")
                    check(meta["ok"] and meta["target"] == target and meta["kernel_symbol"] == job[role + "_entry"], label + ": " + role + " export provenance")
                    if role == "reference":
                        check(meta["rewrites"] == [] and meta["schedule"] == dict(threads=tile // reference_width, vector_width=reference_width), label + ": reference schedule")
                        check(meta.get("local_repair") is None, label + ": reference must not use local template")
                        check_export_artifacts(run, meta, check, label + " reference", compare_snapshot=False)
                        if local is not None:
                            reference_source = (ptx.parent / "kernel.cu").read_text(encoding="utf-8")
                            operation = "+" if kernel == "f32_add" else "*"
                            check(("if (index < numel) Out[index] = X[index] %s Y[index];" % operation) in reference_source
                                  and "cakev.local-repair/" not in reference_source,
                                  label + ": local reference is not the independent one-store kernel")
                adapter = process(directory, label + " adapter", adapter=True)
                check(adapter["command"][-3:-1] == ["-m", "cakev_verify.job_adapter"] and PurePosixPath(adapter["command"][-1].replace("\\", "/")).name == "job.json", label + ": adapter command")
                lines = [line for line in (directory / "stdout.log").read_text(encoding="utf-8").splitlines() if line.strip()]
                raw = json.loads(lines[-1])
                check(raw["verdict"] == verdict and raw["diagnostics"] == verifier["diagnostics"], label + ": raw adapter verdict/diagnostics")
                children = list(directory.glob("volta-*"))
                check(len(children) == 1, label + ": missing or duplicate Volta invocation")
                for child in children:
                    meta = process(child, label + " Volta")
                    check(meta["command"][1:] == volta_arguments(job) and meta["command"] == raw["details"]["command"], label + ": exact Volta command")
                    stdout = (child / "stdout.log").read_text(encoding="utf-8", errors="replace")
                    stderr = (child / "stderr.log").read_text(encoding="utf-8", errors="replace")
                    check(bool(stdout or stderr), label + ": empty Volta output")
                    if verdict == "equivalent":
                        check(meta["returncode"] == 0 and bool(re.search(r"^EQUIVALENT$", stdout, re.MULTILINE)) and raw["details"]["status"] == "EQUIVALENT" and raw["details"]["elements_checked"] == 127, label + ": raw equivalence evidence")
                    elif verdict in ("race", "out_of_bounds"):
                        check(("data race" if verdict == "race" else "out-of-bounds") in stderr.lower(), label + ": raw safety diagnostic")
                    elif verdict == "unsupported":
                        check(raw["details"]["status"] == "UNSUPPORTED", label + ": unsupported status mapping")
                        if candidate["rewrites"] != ["value_trap"]:
                            warnings.append(label + ": real verifier unsupported; not a detected bug")
            except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration) as exc:
                errors.append(label + ": invalid/missing artifact: " + str(exc))
        calls = [json.loads(line) for line in (run / "private/tool_calls.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        for call in calls:
            if call["status"] in ("running", "error"):
                errors.append(f"tool {call['sequence']}: {call['status']}: {call.get('error')}")
            elif call["status"] == "interrupted" or (call.get("response") or {}).get("error"):
                warnings.append(f"tool {call['sequence']}: {call['status']}: {(call.get('response') or {}).get('error', call.get('error'))}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append("run evidence: " + str(exc))
    result.update(passed=not errors, clean=not errors and not warnings, verdicts=dict(counts))
    return result


def audit(root):
    root = Path(root)
    configs = [root / "run.json"] if (root / "run.json").is_file() else sorted(root.rglob("run.json"))
    runs = [audit_run(path.parent) for path in configs]
    return dict(passed=bool(runs) and all(r["passed"] for r in runs),
                clean=bool(runs) and all(r["clean"] for r in runs), runs=runs,
                candidates=sum(r["candidates"] for r in runs),
                real_verifier_calls=sum(r["real_verifier_calls"] for r in runs),
                ptx_census_rejections=sum(r["ptx_census_rejections"] for r in runs),
                errors=[] if runs else ["No agent run.json found"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Agent attempt root or one run directory")
    parser.add_argument("--out", type=Path, help="Output JSON path; default: RESULTS/artifact_audit.json")
    args = parser.parse_args()
    result = audit(args.results)
    output = args.out or args.results / "artifact_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).read_bytes()
    (output.parent / "artifact_audit_source.py").write_bytes(source)
    result["audit_source_sha256"] = hashlib.sha256(source).hexdigest()
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, separators=(",", ":")))
    raise SystemExit(0 if result["passed"] else 1)
