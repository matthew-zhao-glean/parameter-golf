#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AUTORESEARCH_DIR = ROOT / "autoresearch"
LOG_DIR = AUTORESEARCH_DIR / "logs"
RESULTS_PATH = AUTORESEARCH_DIR / "results.tsv"
RESULTS_HEADER = (
    "timestamp\tcommit\tbackend\tscript\trun_id\tmetric_name\tval_bpb\tartifact_bytes\tstatus\tdescription\tlog_path\n"
)

FINAL_BPB_PATTERNS = (
    ("final_int8_ttt_lora", re.compile(r"^final_int8_ttt_lora .* val_bpb:([0-9.]+)\b", re.MULTILINE)),
    (
        "final_int8_zlib_roundtrip_exact",
        re.compile(r"^final_int8_zlib_roundtrip_exact .* val_bpb:([0-9.]+)\b", re.MULTILINE),
    ),
)
PYTORCH_ARTIFACT_PATTERN = re.compile(r"^Total submission size int8\+zlib: (\d+) bytes$", re.MULTILINE)
MLX_ARTIFACT_PATTERN = re.compile(r"^serialized_model_int8_zlib:(\d+) bytes\b", re.MULTILINE)
DIAGNOSTICS_PATH_PATTERN = re.compile(r"^diagnostics_json:(.+)$", re.MULTILINE)
PRUNE_PATTERN = re.compile(r"^stopping_early: prune\b", re.MULTILINE)
WALLCLOCK_PATTERN = re.compile(r"^stopping_early: wallclock_cap\b", re.MULTILINE)


@dataclass
class RunResult:
    metric_name: str
    val_bpb: float
    artifact_bytes: int
    status: str
    diagnostics_path: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a parameter-golf training script in an autoresearch-style loop and log the outcome."
    )
    parser.add_argument("--backend", choices=("pytorch", "mlx"), required=True)
    parser.add_argument(
        "--profile",
        choices=("default", "local-mlx"),
        default="default",
        help="Preset environment overrides for common workflows.",
    )
    parser.add_argument("--description", required=True, help="Short TSV-safe description of this experiment.")
    parser.add_argument("--run-id", help="Explicit RUN_ID. Defaults to backend + UTC timestamp.")
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Extra environment variable override. May be passed multiple times.",
    )
    parser.add_argument(
        "--launcher",
        choices=("python", "torchrun"),
        default="torchrun",
        help="How to launch the PyTorch script. MLX always uses python.",
    )
    parser.add_argument(
        "--nproc-per-node",
        type=int,
        default=1,
        help="torchrun --nproc_per_node value for the PyTorch backend.",
    )
    parser.add_argument(
        "--results-path",
        type=Path,
        default=RESULTS_PATH,
        help="TSV to append results to.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=LOG_DIR,
        help="Directory for redirected run logs.",
    )
    return parser.parse_args()


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def default_run_id(backend: str) -> str:
    return f"{backend}_{utc_stamp().lower()}"


def git_short_commit() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    return proc.stdout.strip() or "unknown"


def ensure_results_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(RESULTS_HEADER, encoding="utf-8")


def parse_env_overrides(items: list[str]) -> dict[str, str]:
    env = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--env expects KEY=VALUE, got: {item}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"--env key must be non-empty: {item}")
        env[key] = value
    return env


def build_command(args: argparse.Namespace) -> tuple[list[str], Path]:
    if args.backend == "pytorch":
        script = ROOT / "train_gpt.py"
        if args.launcher == "python":
            cmd = [sys.executable, str(script)]
        else:
            cmd = ["torchrun", "--standalone", f"--nproc_per_node={args.nproc_per_node}", str(script)]
    else:
        script = ROOT / "train_gpt_mlx.py"
        cmd = [sys.executable, str(script)]
    return cmd, script


def profile_env_overrides(profile: str, backend: str) -> dict[str, str]:
    if profile == "default":
        return {}
    if profile == "local-mlx":
        if backend != "mlx":
            raise ValueError("--profile local-mlx only applies to --backend mlx")
        return {
            "ITERATIONS": "200",
            "WARMUP_STEPS": "5",
            "TRAIN_BATCH_TOKENS": "65536",
            "GRAD_ACCUM_STEPS": "4",
            "VAL_BATCH_SIZE": "65536",
            "VAL_MAX_BATCHES": "16",
            "VAL_LOSS_EVERY": "50",
            "TRAIN_LOG_EVERY": "25",
            "MAX_WALLCLOCK_SECONDS": "0",
            "EARLY_STOP_STEP50_MAX_BPB": "2.30",
            "EARLY_STOP_STEP100_MAX_BPB": "2.10",
            "EARLY_STOP_STEP150_MAX_BPB": "1.95",
        }
    raise ValueError(f"Unknown profile: {profile}")


def parse_result(log_text: str, backend: str, script: Path) -> RunResult:
    metric_name = ""
    val_bpb = 0.0
    for name, pattern in FINAL_BPB_PATTERNS:
        match = pattern.search(log_text)
        if match:
            metric_name = name
            val_bpb = float(match.group(1))
            break

    if backend == "pytorch":
        artifact_match = PYTORCH_ARTIFACT_PATTERN.search(log_text)
        artifact_bytes = int(artifact_match.group(1)) if artifact_match else 0
    else:
        artifact_match = MLX_ARTIFACT_PATTERN.search(log_text)
        model_bytes = int(artifact_match.group(1)) if artifact_match else 0
        artifact_bytes = model_bytes + len(script.read_text(encoding="utf-8").encode("utf-8"))

    pruned = bool(PRUNE_PATTERN.search(log_text))
    wallclock_capped = bool(WALLCLOCK_PATTERN.search(log_text))

    if metric_name:
        diagnostics_match = DIAGNOSTICS_PATH_PATTERN.search(log_text)
        diagnostics_path = diagnostics_match.group(1).strip() if diagnostics_match else ""
        return RunResult(
            metric_name=metric_name,
            val_bpb=val_bpb,
            artifact_bytes=artifact_bytes,
            status="pruned" if pruned else ("wallclock_cap" if wallclock_capped else "keep"),
            diagnostics_path=diagnostics_path,
        )
    diagnostics_match = DIAGNOSTICS_PATH_PATTERN.search(log_text)
    diagnostics_path = diagnostics_match.group(1).strip() if diagnostics_match else ""
    return RunResult(metric_name="missing", val_bpb=0.0, artifact_bytes=artifact_bytes, status="crash", diagnostics_path=diagnostics_path)


def append_result(
    results_path: Path,
    *,
    commit: str,
    backend: str,
    script: Path,
    run_id: str,
    result: RunResult,
    description: str,
    log_path: Path,
) -> None:
    safe_description = description.replace("\t", " ").replace("\n", " ").strip()
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with results_path.open("a", encoding="utf-8") as f:
        f.write(
            f"{timestamp}\t{commit}\t{backend}\t{script.name}\t{run_id}\t{result.metric_name}\t"
            f"{result.val_bpb:.8f}\t{result.artifact_bytes}\t{result.status}\t{safe_description}\t"
            f"{log_path.relative_to(ROOT)}\n"
        )


def main() -> int:
    args = parse_args()
    env_overrides = profile_env_overrides(args.profile, args.backend)
    env_overrides.update(parse_env_overrides(args.env))
    run_id = args.run_id or default_run_id(args.backend)
    cmd, script = build_command(args)

    args.log_dir.mkdir(parents=True, exist_ok=True)
    ensure_results_file(args.results_path)
    commit = git_short_commit()
    log_path = args.log_dir / f"{run_id}.log"

    child_env = os.environ.copy()
    child_env["RUN_ID"] = run_id
    child_env.update(env_overrides)

    print(f"backend: {args.backend}")
    print(f"script: {script.name}")
    print(f"run_id: {run_id}")
    print(f"commit: {commit}")
    print(f"profile: {args.profile}")
    print(f"log: {log_path}")
    print(f"command: {' '.join(cmd)}")

    with log_path.open("w", encoding="utf-8") as log_file:
        proc = subprocess.run(
            cmd,
            cwd=ROOT,
            env=child_env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    result = parse_result(log_text, args.backend, script)
    if proc.returncode != 0 and result.status != "keep":
        result.status = "crash"
    append_result(
        args.results_path,
        commit=commit,
        backend=args.backend,
        script=script,
        run_id=run_id,
        result=result,
        description=args.description,
        log_path=log_path,
    )

    print(f"status: {result.status}")
    print(f"metric_name: {result.metric_name}")
    print(f"val_bpb: {result.val_bpb:.8f}")
    print(f"artifact_bytes: {result.artifact_bytes}")
    if result.diagnostics_path:
        print(f"diagnostics_path: {result.diagnostics_path}")
    if result.status != "keep":
        print("log tail:")
        for line in log_text.splitlines()[-20:]:
            print(line)
    return 0 if result.status == "keep" else 1


if __name__ == "__main__":
    raise SystemExit(main())
