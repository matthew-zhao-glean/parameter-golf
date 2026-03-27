#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AUTORESEARCH_DIR = ROOT / "autoresearch"
RESULTS_PATH = AUTORESEARCH_DIR / "results.tsv"
RUN_EXPERIMENT = AUTORESEARCH_DIR / "run_experiment.py"
SCHEMA_PATH = AUTORESEARCH_DIR / "agent_output.schema.json"
DEFAULT_PROGRAM = AUTORESEARCH_DIR / "program_mlx.md"
DEFAULT_TARGET = ROOT / "train_gpt_mlx.py"
LOOP_LOG_DIR = AUTORESEARCH_DIR / "loop_logs"
DEFAULT_BEST_ENV = AUTORESEARCH_DIR / "best_env_mlx_local-mlx.json"
FAILURE_EXPLORER = ROOT / "tools" / "explore_failures.py"
PROTECTED_SNIPPETS = (
    'args.early_stop_bpb_thresholds.get(step)',
    'log(f"diagnostics_json:{diagnostics_path}")',
    'log(f"diagnostics_headline:{diagnostics[\'headline\']}")',
    'stopping_early: prune val_bpb:',
)

TUNABLE_SPECS: dict[str, dict[str, object]] = {
    "TIED_EMBED_LR": {"kind": "float", "default": 0.05, "multipliers": [0.85, 0.93, 1.07, 1.18]},
    "MATRIX_LR": {"kind": "float", "default": 0.04, "multipliers": [0.85, 0.93, 1.07, 1.18]},
    "SCALAR_LR": {"kind": "float", "default": 0.04, "multipliers": [0.85, 0.93, 1.07, 1.18]},
    "CONTROL_LR_SCALE": {"kind": "float", "default": 2.0, "multipliers": [0.75, 0.9, 1.1, 1.25]},
    "BETA1": {"kind": "float", "default": 0.9, "choices": [0.85, 0.9, 0.92, 0.95]},
    "BETA2": {"kind": "float", "default": 0.95, "choices": [0.95, 0.97, 0.98, 0.99]},
    "ADAM_EPS": {"kind": "float", "default": 1e-8, "choices": [1e-9, 1e-8, 3e-8, 1e-7]},
    "MUON_MOMENTUM": {"kind": "float", "default": 0.95, "choices": [0.9, 0.925, 0.95, 0.965, 0.98]},
    "MUON_MOMENTUM_WARMUP_START": {"kind": "float", "default": 0.85, "choices": [0.75, 0.8, 0.85, 0.9]},
    "MUON_MOMENTUM_WARMUP_STEPS": {"kind": "int", "default": 500, "multipliers": [0.5, 0.75, 1.25, 1.5]},
    "MUON_BACKEND_STEPS": {"kind": "int", "default": 5, "choices": [3, 4, 5, 6, 8]},
    "WARMUP_STEPS": {"kind": "int", "default": 20, "choices": [2, 5, 8, 12, 20]},
    "WARMDOWN_ITERS": {"kind": "int", "default": 1200, "multipliers": [0.5, 0.75, 1.25, 1.5]},
    "TRAIN_BATCH_TOKENS": {"kind": "int", "default": 65_536, "choices": [32_768, 49_152, 65_536, 98_304, 131_072]},
    "GRAD_ACCUM_STEPS": {"kind": "int", "default": 4, "choices": [2, 4, 8]},
    "TRAIN_SEQ_LEN": {"kind": "int", "default": 1024, "choices": [512, 768, 1024, 1536, 2048]},
    "MLX_MAX_MICROBATCH_TOKENS": {"kind": "int", "default": 8_192, "choices": [4_096, 8_192, 16_384, 32_768]},
    "TIED_EMBED_INIT_STD": {"kind": "float", "default": 0.005, "choices": [0.0025, 0.005, 0.0075, 0.01]},
    "LOGIT_SOFTCAP": {"kind": "float", "default": 30.0, "choices": [20.0, 24.0, 30.0, 36.0, 48.0]},
    "QK_GAIN_INIT": {"kind": "float", "default": 1.5, "choices": [1.0, 1.25, 1.5, 1.75, 2.0]},
    "GRAD_CLIP_NORM": {"kind": "float", "default": 0.0, "choices": [0.0, 0.5, 1.0, 2.0]},
    "EVAL_PREV_TOKEN_CACHE_SIZE": {"kind": "int", "default": 256, "choices": [0, 64, 128, 256, 512]},
    "EVAL_PREV_TOKEN_CACHE_MIX": {"kind": "float", "default": 0.2, "choices": [0.0, 0.1, 0.2, 0.3, 0.4]},
    "EVAL_PREV_TOKEN_CACHE_MIN_COUNT": {"kind": "int", "default": 2, "choices": [1, 2, 3, 4]},
}

ABLATION_SPECS: dict[str, dict[str, object]] = {
    "ablate_recurrence": {
        "env": {"DECODER_RECURRENCE_STEPS": "0"},
        "idea_family": "ablation",
        "hypothesis": "Disable decoder-tail recurrence to test whether it is still helping the current stack or blocking newer mechanisms.",
    },
    "ablate_shift_mix": {
        "env": {"ENABLE_SHIFT_MIX": "0"},
        "idea_family": "ablation",
        "hypothesis": "Disable causal hidden-state shift mixing to test whether the current stack still benefits from this lexical path.",
    },
    "ablate_embed_shift": {
        "env": {"ENABLE_EMBED_SHIFT": "0"},
        "idea_family": "ablation",
        "hypothesis": "Disable previous-embedding lexical shortcuts to test whether they are complementary or redundant with newer token-feature paths.",
    },
    "ablate_skip_gates": {
        "env": {"ENABLE_SKIP_GATES": "0"},
        "idea_family": "ablation",
        "hypothesis": "Disable skip gating to test whether adaptive encoder-decoder routing is still improving the current stack.",
    },
    "ablate_token_features": {
        "env": {
            "ENABLE_TOKEN_FEATURES": "0",
            "ENABLE_OUTPUT_TOKEN_FEATURES": "0",
            "ENABLE_LOGIT_TOKEN_FEATURES": "0",
        },
        "idea_family": "ablation",
        "hypothesis": "Disable tokenizer-derived feature paths to measure how much of the current gain depends on explicit token metadata.",
    },
    "ablate_prev_token_cache": {
        "env": {"ENABLE_PREV_TOKEN_CACHE": "0"},
        "idea_family": "ablation",
        "hypothesis": "Disable the symbolic previous-token cache to measure how much of the current local win depends on this eval-time mechanism.",
    },
    "ablate_continuous_cache": {
        "env": {"ENABLE_CONTINUOUS_CACHE": "0"},
        "idea_family": "ablation",
        "hypothesis": "Disable the continuous hidden-state cache to test whether it is contributing beyond the symbolic cache.",
    },
}

FEATURE_REGISTRY: tuple[dict[str, object], ...] = (
    {
        "name": "decoder_recurrence",
        "env_key": "DECODER_RECURRENCE_STEPS",
        "kind": "int_positive",
        "default": 1,
        "description": "Shared decoder-tail recurrence",
    },
    {
        "name": "shift_mix",
        "env_key": "ENABLE_SHIFT_MIX",
        "kind": "bool",
        "default": "1",
        "description": "Causal hidden-state shift mixing",
    },
    {
        "name": "embed_shift",
        "env_key": "ENABLE_EMBED_SHIFT",
        "kind": "bool",
        "default": "1",
        "description": "Previous-embedding lexical shortcut",
    },
    {
        "name": "skip_gates",
        "env_key": "ENABLE_SKIP_GATES",
        "kind": "bool",
        "default": "1",
        "description": "Token-conditioned encoder/decoder skip routing",
    },
    {
        "name": "token_features",
        "env_key": "ENABLE_TOKEN_FEATURES",
        "kind": "bool",
        "default": "1",
        "description": "Input-side tokenizer metadata features",
    },
    {
        "name": "output_token_features",
        "env_key": "ENABLE_OUTPUT_TOKEN_FEATURES",
        "kind": "bool",
        "default": "1",
        "description": "Output-side token metadata projection",
    },
    {
        "name": "logit_token_features",
        "env_key": "ENABLE_LOGIT_TOKEN_FEATURES",
        "kind": "bool",
        "default": "1",
        "description": "Metadata-conditioned logit biases",
    },
    {
        "name": "context_token_logits",
        "env_key": "ENABLE_CONTEXT_TOKEN_LOGITS",
        "kind": "bool",
        "default": "1",
        "description": "Context-conditioned token logit adapter",
    },
    {
        "name": "prev_token_cache",
        "env_key": "ENABLE_PREV_TOKEN_CACHE",
        "kind": "bool",
        "default": "1",
        "description": "Eval-time symbolic previous-token cache",
    },
    {
        "name": "continuous_cache",
        "env_key": "ENABLE_CONTINUOUS_CACHE",
        "kind": "bool",
        "default": "1",
        "description": "Eval-time continuous hidden-state cache",
    },
)


@dataclass
class ResultRow:
    timestamp: str
    commit: str
    backend: str
    script: str
    run_id: str
    metric_name: str
    val_bpb: float
    artifact_bytes: int
    status: str
    description: str
    log_path: str


@dataclass
class PriorAttempt:
    iteration: int
    idea_family: str
    description: str
    hypothesis: str
    novelty_vs_prior_art: str
    decision: str
    status: str
    val_bpb: float
    artifact_bytes: int
    log_path: str
    crash_excerpt: str
    diagnostics_headline: str
    parent_feature_signature: str
    child_feature_signature: str
    feature_states: list[FeatureState]


@dataclass
class CandidateScore:
    composite: float
    val_bpb: float
    artifact_penalty: float
    complexity_penalty: float
    family_bonus: float


@dataclass
class FeatureState:
    name: str
    description: str
    enabled: bool
    value: str


@dataclass
class BeamCandidate:
    label: str
    file_text: str
    env_overrides: dict[str, str]
    row: ResultRow | None
    score: CandidateScore | None
    feature_signature: str
    selection_count: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Autoresearch-style controller for Parameter Golf.")
    parser.add_argument("--backend", choices=("mlx", "pytorch"), default="mlx")
    parser.add_argument("--profile", default="local-mlx", help="Experiment profile passed to run_experiment.py.")
    parser.add_argument("--program", type=Path, default=DEFAULT_PROGRAM)
    parser.add_argument("--target-file", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--iterations", type=int, default=3, help="Number of agent/edit/eval iterations to run.")
    parser.add_argument("--beam-width", type=int, default=1, help="Number of parent stacks to retain and branch from. Use 1 for greedy search.")
    parser.add_argument("--improvement-threshold", type=float, default=0.0)
    parser.add_argument("--artifact-limit-bytes", type=int, default=16_000_000)
    parser.add_argument("--artifact-soft-limit-bytes", type=int, default=12_000_000)
    parser.add_argument("--artifact-penalty-weight", type=float, default=0.03)
    parser.add_argument("--complexity-penalty-weight", type=float, default=0.01)
    parser.add_argument("--family-bonus-weight", type=float, default=0.005)
    parser.add_argument("--tune-every", type=int, default=3, help="Run an env-only hyperparameter mutation every N iterations. Use 0 to disable.")
    parser.add_argument("--ablate-every", type=int, default=0, help="Run an env-only ablation every N iterations. Use 0 to disable.")
    parser.add_argument("--combo-every", type=int, default=0, help="Run an env-only combo/revisit iteration every N iterations. Use 0 to disable.")
    parser.add_argument(
        "--rotate-train-subset-shards",
        type=int,
        default=0,
        help="If >0, override TRAIN_FILES each iteration with a rotating window of this many train shards.",
    )
    parser.add_argument(
        "--rotate-train-subset-step",
        type=int,
        default=1,
        help="How many shard positions to advance between iterations when rotating TRAIN_FILES.",
    )
    parser.add_argument("--random-seed", type=int, default=1337)
    parser.add_argument("--best-env-path", type=Path, default=DEFAULT_BEST_ENV)
    parser.add_argument(
        "--agent-cmd",
        default="codex exec --full-auto --skip-git-repo-check -C {repo} --output-schema {schema} -o {message_file} -",
        help="Shell command template used to invoke the agent. Placeholders: {repo} {schema} {message_file}",
    )
    parser.add_argument("--model", help="Optional model name forwarded to codex exec.")
    parser.add_argument("--search", action="store_true", help="Enable web search for the Codex agent.")
    parser.add_argument("--results-path", type=Path, default=RESULTS_PATH)
    parser.add_argument(
        "--experiment-env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Extra environment override forwarded to run_experiment.py. Repeatable.",
    )
    parser.add_argument(
        "--description-prefix",
        default="loop",
        help="Prefix added to experiment descriptions written by the agent.",
    )
    parser.add_argument("--allow-dirty-target", action="store_true", help="Allow starting with modified target file.")
    parser.add_argument("--require-diagnostics", action="store_true", help="Fail a run if MLX diagnostics are missing from the training log.")
    return parser.parse_args()


def run_checked(cmd: list[str], *, cwd: Path, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=cwd,
        input=input_text,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )


def git_status_porcelain() -> list[str]:
    proc = run_checked(["git", "status", "--short"], cwd=ROOT)
    return [line for line in proc.stdout.splitlines() if line.strip()]


def ensure_start_state(target_file: Path, allow_dirty_target: bool) -> None:
    status = git_status_porcelain()
    if not status:
        return
    dirty_target = any(line.endswith(str(target_file.relative_to(ROOT))) for line in status)
    if dirty_target and not allow_dirty_target:
        raise SystemExit(
            f"Refusing to start because {target_file} has uncommitted changes. "
            f"Commit them first or pass --allow-dirty-target."
        )


def parse_results(results_path: Path) -> list[ResultRow]:
    if not results_path.exists():
        return []
    rows: list[ResultRow] = []
    with results_path.open("r", encoding="utf-8") as f:
        header = f.readline()
        if not header:
            return rows
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 11:
                continue
            rows.append(
                ResultRow(
                    timestamp=parts[0],
                    commit=parts[1],
                    backend=parts[2],
                    script=parts[3],
                    run_id=parts[4],
                    metric_name=parts[5],
                    val_bpb=float(parts[6]),
                    artifact_bytes=int(parts[7]),
                    status=parts[8],
                    description=parts[9],
                    log_path=parts[10],
                )
            )
    return rows


def best_result(rows: list[ResultRow], backend: str, script_name: str) -> ResultRow | None:
    matches = [row for row in rows if row.backend == backend and row.script == script_name and row.status == "keep"]
    if not matches:
        return None
    return min(matches, key=lambda row: row.val_bpb)


def tail_results(rows: list[ResultRow], backend: str, script_name: str, limit: int = 5) -> str:
    matches = [row for row in rows if row.backend == backend and row.script == script_name]
    if not matches:
        return "No prior results recorded."
    tail = matches[-limit:]
    return "\n".join(
        f"- {row.timestamp} desc={row.description} val_bpb={row.val_bpb:.6f} status={row.status} artifact={row.artifact_bytes}"
        for row in tail
    )


def load_prior_attempts(limit: int = 12) -> list[PriorAttempt]:
    summaries = sorted(AUTORESEARCH_DIR.glob("loop_logs/*/iter_*/summary.json"))
    attempts: list[PriorAttempt] = []
    for summary_path in summaries[-limit:]:
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        result = payload.get("result", {})
        log_path = result.get("log_path", "")
        crash_excerpt = extract_crash_excerpt(ROOT / log_path) if log_path else ""
        hypothesis = str(payload.get("hypothesis", ""))
        description = str(payload.get("description", ""))
        novelty = str(payload.get("novelty_vs_prior_art", ""))
        idea_family = str(payload.get("idea_family", "")).strip() or infer_idea_family(description, hypothesis, novelty)
        raw_feature_states = payload.get("feature_states", [])
        parsed_feature_states: list[FeatureState] = []
        if isinstance(raw_feature_states, list):
            for row in raw_feature_states:
                if not isinstance(row, dict):
                    continue
                parsed_feature_states.append(
                    FeatureState(
                        name=str(row.get("name", "")),
                        description=str(row.get("description", "")),
                        enabled=bool(row.get("enabled", False)),
                        value=str(row.get("value", "")),
                    )
                )
        child_signature = str(payload.get("child_feature_signature", ""))
        if not child_signature and parsed_feature_states:
            child_signature = feature_signature(parsed_feature_states)
        parent_signature = str(payload.get("parent_feature_signature", "")) or child_signature
        attempts.append(
            PriorAttempt(
                iteration=int(payload.get("iteration", 0)),
                idea_family=idea_family,
                description=description,
                hypothesis=hypothesis,
                novelty_vs_prior_art=novelty,
                decision=str(payload.get("decision", "")),
                status=str(result.get("status", "")),
                val_bpb=float(result.get("val_bpb", 0.0)),
                artifact_bytes=int(result.get("artifact_bytes", 0)),
                log_path=log_path,
                crash_excerpt=crash_excerpt,
                diagnostics_headline=str(payload.get("diagnostics_headline", "")),
                parent_feature_signature=parent_signature,
                child_feature_signature=child_signature,
                feature_states=parsed_feature_states,
            )
        )
    return attempts


def infer_idea_family(description: str, hypothesis: str, novelty: str) -> str:
    text = f"{description} {hypothesis} {novelty}".lower()
    if any(token in text for token in ("skip_rms_norm", "skip activations", "skip path", "u-net", "unet", "residual mixing", "resid mix")):
        return "architecture_non_recurrent"
    if any(token in text for token in ("recur", "recurr", "shared-core", "shared core", "extra depth", "final-block recurrence")):
        return "recurrence"
    if any(token in text for token in ("tokenizer", "bpe", "sentencepiece", "compression", "quant", "int8", "int6", "artifact")):
        return "compression_tokenizer"
    if any(token in text for token in ("test-time", "ttt", "lora", "adaptation at eval", "inference-time")):
        return "test_time_compute"
    if any(token in text for token in ("lr", "warmdown", "warmup", "optimizer", "muon", "adam", "schedule", "momentum")):
        return "optimizer_schedule"
    if any(token in text for token in ("sliding window", "stride", "eval", "evaluation", "context for eval")):
        return "evaluation"
    if any(token in text for token in ("architecture", "skip", "residual", "u-net", "unet", "depth", "block")):
        return "architecture_non_recurrent"
    return "other"


def extract_crash_excerpt(log_path: Path, tail_lines: int = 12) -> str:
    if not log_path.exists():
        return ""
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    interesting = [line for line in lines if "Traceback" in line or "Error" in line or "Exception" in line or "ValueError" in line]
    if interesting:
        return " | ".join(interesting[-3:])
    return " | ".join(lines[-tail_lines:])


def format_prior_attempts(attempts: list[PriorAttempt]) -> str:
    if not attempts:
        return "No prior loop attempts recorded."
    lines = []
    for attempt in attempts:
        line = (
            f"- family={attempt.idea_family} desc={attempt.description} decision={attempt.decision} status={attempt.status} "
            f"val_bpb={attempt.val_bpb:.6f} parent={attempt.parent_feature_signature or '?'} "
            f"child={attempt.child_feature_signature or '?'} hypothesis={attempt.hypothesis}"
        )
        if attempt.diagnostics_headline:
            line += f" diagnostics={attempt.diagnostics_headline}"
        if attempt.status != "keep" and attempt.crash_excerpt:
            line += f" crash_excerpt={attempt.crash_excerpt}"
        lines.append(line)
    return "\n".join(lines)


def recent_families(attempts: list[PriorAttempt], limit: int = 2) -> list[str]:
    return [attempt.idea_family for attempt in attempts[-limit:]]


def blocked_families(attempts: list[PriorAttempt]) -> list[str]:
    recent = recent_families(attempts, limit=2)
    blocked: list[str] = []
    if len(recent) == 2 and recent[0] == "recurrence" and recent[1] == "recurrence":
        blocked.append("recurrence")
    return blocked


def feature_signature(states: list[FeatureState]) -> str:
    enabled = sorted(state.name for state in states if state.enabled)
    return "+".join(enabled) if enabled else "baseline"


def stack_drift_count(a: list[FeatureState], b: list[FeatureState]) -> int:
    a_map = {state.name: state.enabled for state in a}
    b_map = {state.name: state.enabled for state in b}
    keys = set(a_map) | set(b_map)
    return sum(1 for key in keys if a_map.get(key, False) != b_map.get(key, False))


def revisitable_attempts(
    attempts: list[PriorAttempt],
    current_states: list[FeatureState],
    *,
    min_stack_drift: int = 2,
    limit: int = 4,
) -> list[PriorAttempt]:
    eligible: list[PriorAttempt] = []
    seen: set[str] = set()
    for attempt in reversed(attempts):
        if attempt.decision != "revert":
            continue
        if attempt.description in seen:
            continue
        if not attempt.feature_states:
            continue
        if stack_drift_count(attempt.feature_states, current_states) < min_stack_drift:
            continue
        seen.add(attempt.description)
        eligible.append(attempt)
        if len(eligible) >= limit:
            break
    return list(reversed(eligible))


def format_revisitable_attempts(attempts: list[PriorAttempt]) -> str:
    if not attempts:
        return "No rejected ideas are currently eligible for retry under the changed stack."
    return "\n".join(
        f"- desc={attempt.description} family={attempt.idea_family} prior_parent={attempt.parent_feature_signature or attempt.child_feature_signature or '?'} "
        f"prior_val_bpb={attempt.val_bpb:.6f} why_failed_then={attempt.hypothesis}"
        for attempt in attempts
    )


def diagnostics_from_log(log_path: Path) -> dict[str, object] | None:
    if not log_path.exists():
        return None
    text = log_path.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"^diagnostics_json:(.+)$", text, re.MULTILINE)
    if not match:
        return None
    diag_path = Path(match.group(1).strip())
    if not diag_path.is_absolute():
        diag_path = (ROOT / diag_path).resolve()
    if not diag_path.exists():
        return None
    return json.loads(diag_path.read_text(encoding="utf-8"))


def diagnostics_path_from_log(log_path: Path) -> Path | None:
    if not log_path.exists():
        return None
    text = log_path.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"^diagnostics_json:(.+)$", text, re.MULTILINE)
    if not match:
        return None
    diag_path = Path(match.group(1).strip())
    if not diag_path.is_absolute():
        diag_path = (ROOT / diag_path).resolve()
    return diag_path if diag_path.exists() else None


def compact_diagnostics(diag: dict[str, object] | None) -> str:
    if not diag:
        return "No diagnostics available."
    headline = str(diag.get("headline", "")).strip()
    overall = diag.get("overall", {})
    avg_entropy = float(overall.get("avg_entropy", 0.0)) if isinstance(overall, dict) else 0.0
    if headline:
        return f"{headline}; avg_entropy={avg_entropy:.3f}"
    return f"avg_entropy={avg_entropy:.3f}"


def diagnostics_required(args: argparse.Namespace) -> bool:
    return args.require_diagnostics or args.backend == "mlx"


def failure_exploration_from_log(log_path: Path) -> str:
    diag_path = diagnostics_path_from_log(log_path)
    if diag_path is None or not FAILURE_EXPLORER.exists():
        return "No failure exploration available."
    proc = run_checked(
        [sys.executable, str(FAILURE_EXPLORER), "--diagnostics", str(diag_path)],
        cwd=ROOT,
    )
    if proc.returncode != 0:
        return "Failure exploration failed."
    text = proc.stdout.strip()
    return text if text else "No failure exploration available."


def build_prompt(
    *,
    program_text: str,
    target_file: Path,
    backend: str,
    profile: str,
    best_row: ResultRow | None,
    recent_results: str,
    prior_attempts: str,
    blocked_family_text: str,
    best_diagnostics: str,
    failure_exploration_text: str,
    feature_stack_text: str,
    current_feature_signature: str,
    revisitable_attempts_text: str,
    iteration: int,
    total_iterations: int,
) -> str:
    best_text = (
        f"Current best local result: val_bpb={best_row.val_bpb:.8f} description={best_row.description} artifact_bytes={best_row.artifact_bytes}."
        if best_row is not None
        else "There is no accepted local result yet. Establish or improve the baseline."
    )
    return f"""You are running one iteration of an autoresearch loop in the Parameter Golf repository.

Read and follow this program prompt exactly:

{program_text}

Controller context:
- Target file to edit: {target_file.relative_to(ROOT)}
- Backend: {backend}
- Experiment profile: {profile}
- Iteration: {iteration}/{total_iterations}
- {best_text}

Recent local results:
{recent_results}

Prior loop attempts:
{prior_attempts}

Family constraint:
{blocked_family_text}

Current best diagnostics:
{best_diagnostics}

Failure exploration of current best:
{failure_exploration_text}

Current active feature stack:
{feature_stack_text}

Current feature signature:
{current_feature_signature}

Rejected ideas that may be worth retrying because the stack has changed:
{revisitable_attempts_text}

Instructions for this iteration:
1. Inspect the target file, current results, and local prior-art notes before deciding on a change.
2. If search is available, do a short targeted literature search for the chosen idea family before editing.
3. Make one bounded but meaningful research move in the target file. This may be additive, subtractive, replacement-oriented, or interaction-aware rather than purely additive.
4. Do not run training yourself. The controller will run the experiment after you finish editing.
5. Do not modify files outside the target file.
6. Do not edit the autoresearch scripts or prompt files.
7. Do not edit protected infrastructure inside the target file. In practice this means diagnostics helpers, hard-example extraction, early-pruning logic, metric-reporting/logging lines, and existing `ENABLE_*` toggle plumbing are read-only.
8. Protected-region edits are rejected by the controller, so if your idea seems to require them, choose a different implementation approach.
9. Use the diagnostics and failure exploration to target a concrete weakness when possible instead of only optimizing the aggregate score.
10. Keep the change bounded and explain why it is novel relative to existing prior art.
11. You are not required to be greedy. It is acceptable to replace, simplify, or remove part of the current stack if you believe it is blocking a better combination.
12. Avoid repeating prior failed ideas unless you are explicitly fixing the failure mode or the parent stack has materially changed and you can state why that changes the interaction.
13. Your chosen `idea_family` must respect the family constraint.
14. If you add a substantial new mechanism, prefer to make it ablation-friendly via a small env-controlled toggle or zero-init gate when practical.

Your final response must match the JSON schema. Use a short TSV-safe `description` for this experiment and fill in `research_summary` plus `research_queries`.
"""


def shlex_split(command: str) -> list[str]:
    import shlex

    return shlex.split(command)


def parse_env_items(items: list[str]) -> dict[str, str]:
    env: dict[str, str] = {}
    for item in items:
        key, value = item.split("=", 1)
        env[key] = value
    return env


def resolve_data_path(data_path: str) -> Path:
    path = Path(data_path)
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def rotating_train_subset_env(
    *,
    env: dict[str, str],
    iteration: int,
    subset_shards: int,
    subset_step: int,
) -> tuple[dict[str, str], dict[str, object] | None]:
    if subset_shards <= 0:
        return {}, None
    data_path = env.get("DATA_PATH", "./data/datasets/fineweb10B_sp1024")
    train_files = sorted(resolve_data_path(data_path).glob("fineweb_train_*.bin"))
    if not train_files:
        raise FileNotFoundError(f"No train shards found under DATA_PATH={data_path}")
    window = min(subset_shards, len(train_files))
    step = max(subset_step, 1)
    start = ((iteration - 1) * step) % len(train_files)
    selected = [train_files[(start + offset) % len(train_files)] for offset in range(window)]
    override = {"TRAIN_FILES": ",".join(str(path) for path in selected)}
    metadata = {
        "start_index": start,
        "count": window,
        "total_available": len(train_files),
        "selected": [str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path) for path in selected],
    }
    return override, metadata


def load_best_env(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_best_env(path: Path, env: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(env, indent=2, sort_keys=True), encoding="utf-8")


def feature_states(env: dict[str, str]) -> list[FeatureState]:
    states: list[FeatureState] = []
    for feature in FEATURE_REGISTRY:
        key = str(feature["env_key"])
        raw_value = env.get(key, str(feature["default"]))
        kind = str(feature["kind"])
        if kind == "bool":
            enabled = raw_value not in {"0", "false", "False"}
        elif kind == "int_positive":
            enabled = int(raw_value) > 0
        else:
            enabled = bool(raw_value)
        states.append(
            FeatureState(
                name=str(feature["name"]),
                description=str(feature["description"]),
                enabled=enabled,
                value=str(raw_value),
            )
        )
    return states


def format_feature_states(states: list[FeatureState]) -> str:
    if not states:
        return "No tracked feature flags."
    lines = []
    for state in states:
        status = "on" if state.enabled else "off"
        lines.append(f"- {state.name}: {status} ({state.value}) :: {state.description}")
    return "\n".join(lines)


def feature_state_compact(states: list[FeatureState]) -> str:
    return ", ".join(f"{state.name}={'on' if state.enabled else 'off'}" for state in states)


def current_tunable_value(env: dict[str, str], key: str) -> object:
    spec = TUNABLE_SPECS[key]
    if key not in env:
        return spec["default"]
    if spec["kind"] == "int":
        return int(env[key])
    return float(env[key])


def mutate_env(rng: random.Random, env: dict[str, str], attempts: list[PriorAttempt]) -> tuple[dict[str, str], dict[str, object]]:
    blocked = blocked_families(attempts)
    tunable_keys = list(TUNABLE_SPECS.keys())
    key = rng.choice(tunable_keys)
    spec = TUNABLE_SPECS[key]
    current = current_tunable_value(env, key)
    if "choices" in spec:
        candidates = [choice for choice in spec["choices"] if choice != current]
        new_value = rng.choice(candidates)
    else:
        candidates = []
        for mult in spec["multipliers"]:
            if spec["kind"] == "int":
                candidate = max(1, int(round(float(current) * float(mult))))
            else:
                candidate = round(float(current) * float(mult), 6)
            if candidate != current:
                candidates.append(candidate)
        new_value = rng.choice(candidates)
    new_env = dict(env)
    if spec["kind"] == "int":
        new_env[key] = str(int(new_value))
    else:
        new_env[key] = f"{float(new_value):.6g}"
    hypothesis = (
        f"Mutate {key} from {current} to {new_env[key]} to improve local proxy optimization dynamics "
        f"without changing the architecture."
    )
    payload = {
        "idea_family": "optimizer_schedule",
        "research_summary": "Controller-generated hyperparameter mutation; no separate literature step for this env-only tuning iteration.",
        "research_queries": [],
        "description": f"tune_{key.lower()}_{str(new_env[key]).replace('.', 'p')}",
        "hypothesis": hypothesis,
        "novelty_vs_prior_art": "Controller-driven env-only hyperparameter mutation rather than a code edit.",
        "files_touched": [],
    }
    return new_env, payload


def ablate_env(rng: random.Random, env: dict[str, str], attempts: list[PriorAttempt]) -> tuple[dict[str, str], dict[str, object]]:
    tried = {attempt.description for attempt in attempts[-24:]}
    candidates = []
    for name, spec in ABLATION_SPECS.items():
        description = name
        if f"loop:{description}" not in tried:
            candidates.append((name, spec))
    pool = candidates if candidates else list(ABLATION_SPECS.items())
    name, spec = rng.choice(pool)
    new_env = dict(env)
    new_env.update(spec["env"])
    payload = {
        "idea_family": spec["idea_family"],
        "research_summary": "Controller-generated ablation iteration to test whether an accepted mechanism is still helping in the current stack.",
        "research_queries": [],
        "description": name,
        "hypothesis": spec["hypothesis"],
        "novelty_vs_prior_art": "Controller-driven ablation rather than a new additive edit.",
        "files_touched": [],
    }
    return new_env, payload


def combo_env(
    rng: random.Random,
    env: dict[str, str],
    attempts: list[PriorAttempt],
) -> tuple[dict[str, str], dict[str, object]]:
    current_states = feature_states(env)
    current_enabled = {state.name for state in current_states if state.enabled}
    toggles_by_name = {
        "decoder_recurrence": ("DECODER_RECURRENCE_STEPS", "0"),
        "shift_mix": ("ENABLE_SHIFT_MIX", "0"),
        "embed_shift": ("ENABLE_EMBED_SHIFT", "0"),
        "skip_gates": ("ENABLE_SKIP_GATES", "0"),
        "token_features": ("ENABLE_TOKEN_FEATURES", "0"),
        "output_token_features": ("ENABLE_OUTPUT_TOKEN_FEATURES", "0"),
        "logit_token_features": ("ENABLE_LOGIT_TOKEN_FEATURES", "0"),
        "prev_token_cache": ("ENABLE_PREV_TOKEN_CACHE", "0"),
        "continuous_cache": ("ENABLE_CONTINUOUS_CACHE", "0"),
    }
    revisitable = revisitable_attempts(attempts, current_states, min_stack_drift=1, limit=8)
    new_env = dict(env)

    if revisitable:
        chosen = rng.choice(revisitable)
        revert_name = None
        candidate_names = [state.name for state in current_states if state.enabled and state.name in toggles_by_name]
        if candidate_names:
            revert_name = rng.choice(candidate_names)
            key, value = toggles_by_name[revert_name]
            new_env[key] = value
        revived_name = None
        for state in chosen.feature_states:
            if state.name not in current_enabled and state.name in toggles_by_name:
                revived_name = state.name
                key, _ = toggles_by_name[revived_name]
                old_value = next((s.value for s in chosen.feature_states if s.name == revived_name), "1")
                new_env[key] = old_value if old_value else "1"
                break
        if revived_name is None and chosen.idea_family == "recurrence":
            revived_name = "decoder_recurrence"
            new_env["DECODER_RECURRENCE_STEPS"] = "1"
        desc_bits = []
        if revert_name:
            desc_bits.append(f"drop_{revert_name}")
        if revived_name:
            desc_bits.append(f"retry_{revived_name}")
        description = "combo_" + "_".join(desc_bits or ["revisit"])
        hypothesis = (
            f"Revisit a previously reverted idea under the current stack by "
            f"{'disabling ' + revert_name if revert_name else 'keeping the current stack'}"
            f"{' and ' if revert_name and revived_name else ''}"
            f"{'re-enabling ' + revived_name if revived_name else 'retesting the old mechanism context'}; "
            f"the earlier failure may have been interaction-specific to parent stack {chosen.parent_feature_signature or chosen.child_feature_signature or '?'}."
        )
        payload = {
            "idea_family": "combo_revisit",
            "research_summary": "Controller-generated combo/revisit iteration to test a previously rejected idea under a changed feature stack.",
            "research_queries": [],
            "description": description,
            "hypothesis": hypothesis,
            "novelty_vs_prior_art": "Controller-driven interaction test across stack changes rather than a single additive edit or pure ablation.",
            "files_touched": [],
        }
        return new_env, payload

    enabled_names = [state.name for state in current_states if state.enabled and state.name in toggles_by_name]
    if len(enabled_names) >= 2:
        chosen = rng.sample(enabled_names, k=2)
        for name in chosen:
            key, value = toggles_by_name[name]
            new_env[key] = value
        payload = {
            "idea_family": "combo_revisit",
            "research_summary": "Controller-generated combo ablation to test interaction effects between multiple currently enabled mechanisms.",
            "research_queries": [],
            "description": f"combo_ablate_{chosen[0]}_{chosen[1]}",
            "hypothesis": f"Disable {chosen[0]} and {chosen[1]} together to test whether their joint interaction is positive, redundant, or harmful.",
            "novelty_vs_prior_art": "Controller-driven two-feature interaction test rather than a pure single-feature ablation.",
            "files_touched": [],
        }
        return new_env, payload

    return ablate_env(rng, env, attempts)


def complexity_penalty(idea_family: str, description: str, env_overrides: dict[str, str]) -> float:
    penalty = 0.0
    if idea_family in {"recurrence", "test_time_compute", "evaluation"}:
        penalty += 1.0
    if "TRAIN_SEQ_LEN" in env_overrides:
        seq_len = int(env_overrides["TRAIN_SEQ_LEN"])
        if seq_len > 1024:
            penalty += min((seq_len - 1024) / 1024.0, 2.0)
    if "DECODER_RECURRENCE_STEPS" in env_overrides:
        penalty += max(int(env_overrides["DECODER_RECURRENCE_STEPS"]) - 1, 0) * 0.75
    text = description.lower()
    if "recur" in text or "ttt" in text or "sliding" in text:
        penalty += 0.5
    return penalty


def family_bonus(idea_family: str) -> float:
    if idea_family == "compression_tokenizer":
        return 1.0
    if idea_family == "optimizer_schedule":
        return 0.35
    if idea_family == "test_time_compute":
        return 0.2
    return 0.0


def score_candidate(
    *,
    val_bpb: float,
    artifact_bytes: int,
    idea_family: str,
    description: str,
    env_overrides: dict[str, str],
    artifact_soft_limit_bytes: int,
    artifact_penalty_weight: float,
    complexity_penalty_weight: float,
    family_bonus_weight: float,
) -> CandidateScore:
    artifact_pen = 0.0
    if artifact_bytes > 0 and artifact_bytes > artifact_soft_limit_bytes:
        overflow_ratio = (artifact_bytes - artifact_soft_limit_bytes) / max(artifact_soft_limit_bytes, 1)
        artifact_pen = artifact_penalty_weight * (1.0 + 4.0 * overflow_ratio)
    comp_pen = complexity_penalty_weight * complexity_penalty(idea_family, description, env_overrides)
    fam_bonus = family_bonus_weight * family_bonus(idea_family)
    composite = val_bpb + artifact_pen + comp_pen - fam_bonus
    return CandidateScore(
        composite=composite,
        val_bpb=val_bpb,
        artifact_penalty=artifact_pen,
        complexity_penalty=comp_pen,
        family_bonus=fam_bonus,
    )


def candidate_sort_key(candidate: BeamCandidate) -> tuple[float, float]:
    if candidate.score is None:
        return (float("inf"), float("inf"))
    row_val = candidate.row.val_bpb if candidate.row is not None else float("inf")
    return (candidate.score.composite, row_val)


def prune_beam(candidates: list[BeamCandidate], width: int) -> list[BeamCandidate]:
    ordered = sorted(candidates, key=candidate_sort_key)
    return ordered[: max(width, 1)]


def choose_parent_index(beam: list[BeamCandidate]) -> int:
    if not beam:
        raise ValueError("beam must not be empty")
    return min(range(len(beam)), key=lambda idx: (beam[idx].selection_count, *candidate_sort_key(beam[idx])))


def call_agent(args: argparse.Namespace, prompt: str, iteration_dir: Path) -> tuple[dict, str]:
    message_file = iteration_dir / "agent_last_message.json"
    command = args.agent_cmd.format(repo=str(ROOT), schema=str(SCHEMA_PATH), message_file=str(message_file))
    cmd = shlex_split(command)
    prompt_insert_at = len(cmd)
    if cmd and cmd[-1] == "-":
        prompt_insert_at -= 1
    exec_index = cmd.index("exec") if "exec" in cmd else 1
    exec_extra_args: list[str] = []
    if args.model:
        exec_extra_args.extend(["--model", args.model])
    cmd[prompt_insert_at:prompt_insert_at] = exec_extra_args
    if args.search:
        cmd[exec_index:exec_index] = ["--search"]
    proc = run_checked(cmd, cwd=ROOT, input_text=prompt)
    (iteration_dir / "agent_stdout.log").write_text(proc.stdout, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"Agent command failed with exit code {proc.returncode}.\n{proc.stdout}")
    if not message_file.exists():
        raise RuntimeError("Agent command completed but did not write the expected output message file.")
    payload = json.loads(message_file.read_text(encoding="utf-8"))
    return payload, proc.stdout


def run_experiment(args: argparse.Namespace, description: str, iteration_dir: Path, extra_env: dict[str, str] | None = None) -> ResultRow:
    cmd = [
        sys.executable,
        str(RUN_EXPERIMENT),
        "--backend",
        args.backend,
        "--profile",
        args.profile,
        "--description",
        description,
        "--results-path",
        str(args.results_path),
    ]
    for env_item in args.experiment_env:
        cmd.extend(["--env", env_item])
    if extra_env:
        for key, value in sorted(extra_env.items()):
            cmd.extend(["--env", f"{key}={value}"])
    proc = run_checked(cmd, cwd=ROOT)
    (iteration_dir / "experiment_stdout.log").write_text(proc.stdout, encoding="utf-8")
    rows = parse_results(args.results_path)
    if not rows:
        raise RuntimeError("run_experiment.py did not produce any results row.")
    row = rows[-1]
    if row.description != description:
        raise RuntimeError("Latest results row does not match the experiment description just launched.")
    return row


def restore_file(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def extract_protected_regions(text: str) -> dict[str, str]:
    lines = text.splitlines()
    regions: dict[str, str] = {}
    for snippet in PROTECTED_SNIPPETS:
        for idx, line in enumerate(lines):
            if snippet in line:
                start = idx
                end = min(len(lines), idx + 80)
                if line.startswith("def "):
                    indent = len(line) - len(line.lstrip())
                    end = len(lines)
                    for j in range(idx + 1, len(lines)):
                        probe = lines[j]
                        stripped = probe.strip()
                        if not stripped:
                            continue
                        probe_indent = len(probe) - len(probe.lstrip())
                        if probe_indent <= indent and not probe.startswith((" ", "\t")):
                            end = j
                            break
                regions[snippet] = "\n".join(lines[start:end])
                break
    return regions


def protected_regions_changed(before_text: str, after_text: str) -> bool:
    return extract_protected_regions(before_text) != extract_protected_regions(after_text)


def main() -> int:
    args = parse_args()
    program_path = args.program.resolve()
    target_file = args.target_file.resolve()
    if not program_path.exists():
        raise SystemExit(f"Program file not found: {program_path}")
    if not target_file.exists():
        raise SystemExit(f"Target file not found: {target_file}")
    ensure_start_state(target_file, args.allow_dirty_target)

    LOOP_LOG_DIR.mkdir(parents=True, exist_ok=True)
    loop_dir = LOOP_LOG_DIR / time.strftime("%Y%m%dT%H%M%S")
    loop_dir.mkdir(parents=True, exist_ok=True)

    program_text = program_path.read_text(encoding="utf-8")
    baseline_text = target_file.read_text(encoding="utf-8")
    rng = random.Random(args.random_seed)
    base_experiment_env = parse_env_items(args.experiment_env)
    best_env_overrides = load_best_env(args.best_env_path)
    rows = parse_results(args.results_path)
    current_best = best_result(rows, args.backend, target_file.name)
    current_best_score: CandidateScore | None = None
    if current_best is not None:
        current_best_score = score_candidate(
            val_bpb=current_best.val_bpb,
            artifact_bytes=current_best.artifact_bytes,
            idea_family="other",
            description=current_best.description,
            env_overrides=best_env_overrides,
            artifact_soft_limit_bytes=args.artifact_soft_limit_bytes,
            artifact_penalty_weight=args.artifact_penalty_weight,
            complexity_penalty_weight=args.complexity_penalty_weight,
            family_bonus_weight=args.family_bonus_weight,
        )

    beam: list[BeamCandidate] = [
        BeamCandidate(
            label=current_best.description if current_best is not None else "workspace_baseline",
            file_text=baseline_text,
            env_overrides=dict(best_env_overrides),
            row=current_best,
            score=current_best_score,
            feature_signature=feature_signature(feature_states({**base_experiment_env, **best_env_overrides})),
        )
    ]

    print(f"loop_dir: {loop_dir}")
    print(f"target_file: {target_file.relative_to(ROOT)}")
    initial_feature_env = dict(base_experiment_env)
    initial_feature_env.update(best_env_overrides)
    print(f"active_features: {feature_state_compact(feature_states(initial_feature_env))}")
    print(f"beam_width: {max(args.beam_width, 1)}")
    if current_best is None:
        print("best_local: none")
    else:
        print(f"best_local: {current_best.val_bpb:.8f} ({current_best.description})")
        print(f"best_local_score: {current_best_score.composite:.8f}" if current_best_score is not None else "best_local_score: n/a")

    for iteration in range(1, args.iterations + 1):
        iter_dir = loop_dir / f"iter_{iteration:03d}"
        iter_dir.mkdir(parents=True, exist_ok=True)
        parent_index = choose_parent_index(beam)
        parent = beam[parent_index]
        parent.selection_count += 1
        restore_file(target_file, parent.file_text)
        before_text = parent.file_text
        attempts = load_prior_attempts()
        recent = tail_results(parse_results(args.results_path), args.backend, target_file.name)
        prior_attempts = format_prior_attempts(attempts)
        blocked = blocked_families(attempts)
        blocked_family_text = (
            f"Blocked families this iteration: {', '.join(blocked)}."
            if blocked
            else "No family is blocked this iteration, but prefer exploration over local hill-climbing."
        )
        best_diagnostics = "No incumbent diagnostics yet."
        failure_exploration_text = "No failure exploration available."
        if current_best is not None:
            best_diagnostics = compact_diagnostics(diagnostics_from_log(ROOT / current_best.log_path))
            failure_exploration_text = failure_exploration_from_log(ROOT / current_best.log_path)
        combo_iteration = args.combo_every > 0 and iteration % args.combo_every == 0
        ablation_iteration = not combo_iteration and args.ablate_every > 0 and iteration % args.ablate_every == 0
        tuning_iteration = not combo_iteration and not ablation_iteration and args.tune_every > 0 and iteration % args.tune_every == 0
        effective_env = dict(base_experiment_env)
        effective_env.update(parent.env_overrides)
        current_feature_states = feature_states(effective_env)
        feature_stack_text = format_feature_states(current_feature_states)
        feature_stack_compact = feature_state_compact(current_feature_states)
        current_feature_signature = feature_signature(current_feature_states)
        revisitable_text = format_revisitable_attempts(revisitable_attempts(attempts, current_feature_states))
        subset_env, subset_meta = rotating_train_subset_env(
            env=effective_env,
            iteration=iteration,
            subset_shards=args.rotate_train_subset_shards,
            subset_step=args.rotate_train_subset_step,
        )
        effective_env.update(subset_env)

        if tuning_iteration or ablation_iteration or combo_iteration:
            agent_payload = None
            if combo_iteration:
                candidate_env, env_payload = combo_env(rng, effective_env, attempts)
            elif ablation_iteration:
                candidate_env, env_payload = ablate_env(rng, effective_env, attempts)
            else:
                candidate_env, env_payload = mutate_env(rng, effective_env, attempts)
            candidate_env.update(subset_env)
            agent_payload = env_payload
            description = f"{args.description_prefix}:{agent_payload['description']}".replace("\t", " ").replace("\n", " ")
            kind = "env_combo" if combo_iteration else ("env_ablate" if ablation_iteration else "env_tune")
            print(f"[iter {iteration}] {kind}")
            print(f"[iter {iteration}] parent: {parent.label} [{parent.feature_signature}]")
            print(f"[iter {iteration}] active_features: {feature_stack_compact}")
            print(f"[iter {iteration}] hypothesis: {agent_payload['hypothesis']}")
            print(f"[iter {iteration}] idea_family: {agent_payload['idea_family']}")
            if subset_meta is not None:
                print(
                    f"[iter {iteration}] train_subset: start={subset_meta['start_index']} "
                    f"count={subset_meta['count']}/{subset_meta['total_available']}"
                )
            print(f"[iter {iteration}] env_delta: {json.dumps(candidate_env, sort_keys=True)}")
            print(f"[iter {iteration}] running experiment: {description}")
            row = run_experiment(args, description, iter_dir, extra_env=candidate_env)
            diag = diagnostics_from_log(ROOT / row.log_path)
            if diagnostics_required(args) and diag is None:
                print(f"[iter {iteration}] missing_diagnostics: {row.log_path}")
                summary = {
                    "iteration": iteration,
                    "idea_family": agent_payload["idea_family"],
                    "research_summary": agent_payload["research_summary"],
                    "research_queries": agent_payload["research_queries"],
                    "description": description,
                    "hypothesis": agent_payload["hypothesis"],
                    "novelty_vs_prior_art": agent_payload["novelty_vs_prior_art"],
                    "files_touched": agent_payload["files_touched"],
                    "env_overrides": candidate_env,
                    "feature_states": [state.__dict__ for state in feature_states(candidate_env)],
                    "parent_feature_signature": current_feature_signature,
                    "child_feature_signature": feature_signature(feature_states(candidate_env)),
                    "train_subset": subset_meta,
                    "result": {
                        "status": "missing_diagnostics",
                        "val_bpb": row.val_bpb,
                        "artifact_bytes": row.artifact_bytes,
                        "log_path": row.log_path,
                    },
                    "diagnostics_headline": "",
                    "decision": "revert",
                }
                (iter_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
                continue
            within_artifact_budget = row.artifact_bytes < args.artifact_limit_bytes if row.artifact_bytes > 0 else True
            candidate_score = score_candidate(
                val_bpb=row.val_bpb,
                artifact_bytes=row.artifact_bytes,
                idea_family=agent_payload["idea_family"],
                description=description,
                env_overrides=candidate_env,
                artifact_soft_limit_bytes=args.artifact_soft_limit_bytes,
                artifact_penalty_weight=args.artifact_penalty_weight,
                complexity_penalty_weight=args.complexity_penalty_weight,
                family_bonus_weight=args.family_bonus_weight,
            )
            improved = current_best_score is None or candidate_score.composite < (current_best_score.composite - args.improvement_threshold)
            acceptable = row.status == "keep" and within_artifact_budget
            summary = {
                "iteration": iteration,
                "idea_family": agent_payload["idea_family"],
                "research_summary": agent_payload["research_summary"],
                "research_queries": agent_payload["research_queries"],
                "description": description,
                "hypothesis": agent_payload["hypothesis"],
                "novelty_vs_prior_art": agent_payload["novelty_vs_prior_art"],
                "files_touched": agent_payload["files_touched"],
                "env_overrides": candidate_env,
                "feature_states": [state.__dict__ for state in feature_states(candidate_env)],
                "parent_feature_signature": current_feature_signature,
                "child_feature_signature": feature_signature(feature_states(candidate_env)),
                "train_subset": subset_meta,
                "result": {
                    "status": row.status,
                    "val_bpb": row.val_bpb,
                    "artifact_bytes": row.artifact_bytes,
                    "log_path": row.log_path,
                },
                "diagnostics_headline": compact_diagnostics(diag),
                "score": {
                    "composite": candidate_score.composite,
                    "artifact_penalty": candidate_score.artifact_penalty,
                    "complexity_penalty": candidate_score.complexity_penalty,
                    "family_bonus": candidate_score.family_bonus,
                },
                "artifact_limit_bytes": args.artifact_limit_bytes,
                "artifact_soft_limit_bytes": args.artifact_soft_limit_bytes,
                "within_artifact_budget": within_artifact_budget,
                "decision": "keep" if acceptable and improved else "revert",
            }
            (iter_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            if acceptable:
                kept_file_text = parent.file_text
                child_env = dict(candidate_env)
                child_states = feature_states(child_env)
                beam.append(
                    BeamCandidate(
                        label=description,
                        file_text=kept_file_text,
                        env_overrides=child_env,
                        row=row,
                        score=candidate_score,
                        feature_signature=feature_signature(child_states),
                    )
                )
                beam = prune_beam(beam, args.beam_width)
            if acceptable and improved:
                current_best = row
                current_best_score = candidate_score
                best_env_overrides = candidate_env
                save_best_env(args.best_env_path, best_env_overrides)
                print(f"[iter {iteration}] kept: val_bpb={row.val_bpb:.8f} composite={candidate_score.composite:.8f}")
            else:
                if row.status == "keep" and not within_artifact_budget:
                    print(
                        f"[iter {iteration}] reverted: artifact_bytes={row.artifact_bytes} "
                        f"limit={args.artifact_limit_bytes} val_bpb={row.val_bpb:.8f}"
                    )
                else:
                    print(
                        f"[iter {iteration}] reverted: status={row.status} val_bpb={row.val_bpb:.8f} "
                        f"composite={candidate_score.composite:.8f}"
                    )
            continue

        prompt = build_prompt(
            program_text=program_text,
            target_file=target_file,
            backend=args.backend,
            profile=args.profile,
            best_row=current_best,
            recent_results=recent,
            prior_attempts=prior_attempts,
            blocked_family_text=blocked_family_text,
            best_diagnostics=best_diagnostics,
            failure_exploration_text=failure_exploration_text,
            feature_stack_text=feature_stack_text,
            current_feature_signature=current_feature_signature,
            revisitable_attempts_text=revisitable_text,
            iteration=iteration,
            total_iterations=args.iterations,
        )
        (iter_dir / "prompt.md").write_text(prompt, encoding="utf-8")

        print(f"[iter {iteration}] agent edit")
        print(f"[iter {iteration}] parent: {parent.label} [{parent.feature_signature}]")
        print(f"[iter {iteration}] active_features: {feature_stack_compact}")
        try:
            agent_payload, _ = call_agent(args, prompt, iter_dir)
        except Exception as exc:
            print(f"[iter {iteration}] agent_failed: {exc}")
            restore_file(target_file, before_text)
            continue

        after_text = target_file.read_text(encoding="utf-8")
        if after_text == before_text:
            print(f"[iter {iteration}] no_change")
            continue
        if protected_regions_changed(before_text, after_text):
            restore_file(target_file, before_text)
            summary = {
                "iteration": iteration,
                "idea_family": agent_payload["idea_family"],
                "research_summary": agent_payload["research_summary"],
                "research_queries": agent_payload["research_queries"],
                "description": f"{args.description_prefix}:{agent_payload['description']}".replace("\t", " ").replace("\n", " "),
                "hypothesis": agent_payload["hypothesis"],
                "novelty_vs_prior_art": agent_payload["novelty_vs_prior_art"],
                "files_touched": agent_payload["files_touched"],
                "parent_feature_signature": current_feature_signature,
                "child_feature_signature": current_feature_signature,
                "result": {
                    "status": "protected_region_modified",
                    "val_bpb": 0.0,
                    "artifact_bytes": 0,
                    "log_path": "",
                },
                "diagnostics_headline": "",
                "decision": "revert",
            }
            (iter_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[iter {iteration}] protected_region_modified")
            continue

        description = f"{args.description_prefix}:{agent_payload['description']}".replace("\t", " ").replace("\n", " ")
        idea_family = agent_payload["idea_family"]
        if idea_family in blocked:
            restore_file(target_file, before_text)
            summary = {
                "iteration": iteration,
                "idea_family": idea_family,
                "research_summary": agent_payload["research_summary"],
                "research_queries": agent_payload["research_queries"],
                "description": description,
                "hypothesis": agent_payload["hypothesis"],
                "novelty_vs_prior_art": agent_payload["novelty_vs_prior_art"],
                "files_touched": agent_payload["files_touched"],
                "parent_feature_signature": current_feature_signature,
                "child_feature_signature": current_feature_signature,
                "result": {
                    "status": "blocked",
                    "val_bpb": 0.0,
                    "artifact_bytes": 0,
                    "log_path": ""
                },
                "diagnostics_headline": "",
                "decision": "revert"
            }
            (iter_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[iter {iteration}] blocked_family: {idea_family}")
            continue
        print(f"[iter {iteration}] hypothesis: {agent_payload['hypothesis']}")
        print(f"[iter {iteration}] idea_family: {idea_family}")
        if subset_meta is not None:
            print(
                f"[iter {iteration}] train_subset: start={subset_meta['start_index']} "
                f"count={subset_meta['count']}/{subset_meta['total_available']}"
            )
        print(f"[iter {iteration}] running experiment: {description}")
        row = run_experiment(args, description, iter_dir, extra_env=effective_env)
        diag = diagnostics_from_log(ROOT / row.log_path)
        if diagnostics_required(args) and diag is None:
            restore_file(target_file, parent.file_text)
            summary = {
                "iteration": iteration,
                "idea_family": idea_family,
                "research_summary": agent_payload["research_summary"],
                "research_queries": agent_payload["research_queries"],
                "description": description,
                "hypothesis": agent_payload["hypothesis"],
                "novelty_vs_prior_art": agent_payload["novelty_vs_prior_art"],
                "files_touched": agent_payload["files_touched"],
                "env_overrides": effective_env,
                "feature_states": [state.__dict__ for state in feature_states(effective_env)],
                "parent_feature_signature": current_feature_signature,
                "child_feature_signature": feature_signature(feature_states(effective_env)),
                "train_subset": subset_meta,
                "result": {
                    "status": "missing_diagnostics",
                    "val_bpb": row.val_bpb,
                    "artifact_bytes": row.artifact_bytes,
                    "log_path": row.log_path,
                },
                "diagnostics_headline": "",
                "decision": "revert",
            }
            (iter_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[iter {iteration}] missing_diagnostics: {row.log_path}")
            continue
        within_artifact_budget = row.artifact_bytes < args.artifact_limit_bytes if row.artifact_bytes > 0 else True
        candidate_score = score_candidate(
            val_bpb=row.val_bpb,
            artifact_bytes=row.artifact_bytes,
            idea_family=idea_family,
            description=description,
            env_overrides=effective_env,
            artifact_soft_limit_bytes=args.artifact_soft_limit_bytes,
            artifact_penalty_weight=args.artifact_penalty_weight,
            complexity_penalty_weight=args.complexity_penalty_weight,
            family_bonus_weight=args.family_bonus_weight,
        )
        improved = current_best_score is None or candidate_score.composite < (current_best_score.composite - args.improvement_threshold)
        acceptable = row.status == "keep" and within_artifact_budget

        summary = {
            "iteration": iteration,
            "idea_family": idea_family,
            "research_summary": agent_payload["research_summary"],
            "research_queries": agent_payload["research_queries"],
            "description": description,
            "hypothesis": agent_payload["hypothesis"],
            "novelty_vs_prior_art": agent_payload["novelty_vs_prior_art"],
            "files_touched": agent_payload["files_touched"],
            "env_overrides": effective_env,
            "feature_states": [state.__dict__ for state in feature_states(effective_env)],
            "parent_feature_signature": current_feature_signature,
            "child_feature_signature": feature_signature(feature_states(effective_env)),
            "train_subset": subset_meta,
            "result": {
                "status": row.status,
                "val_bpb": row.val_bpb,
                "artifact_bytes": row.artifact_bytes,
                "log_path": row.log_path,
            },
            "diagnostics_headline": compact_diagnostics(diag),
            "score": {
                "composite": candidate_score.composite,
                "artifact_penalty": candidate_score.artifact_penalty,
                "complexity_penalty": candidate_score.complexity_penalty,
                "family_bonus": candidate_score.family_bonus,
            },
            "artifact_limit_bytes": args.artifact_limit_bytes,
            "artifact_soft_limit_bytes": args.artifact_soft_limit_bytes,
            "within_artifact_budget": within_artifact_budget,
            "decision": "keep" if acceptable and improved else "revert",
        }
        (iter_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        if acceptable:
            child_env = dict(effective_env)
            child_states = feature_states(child_env)
            beam.append(
                BeamCandidate(
                    label=description,
                    file_text=after_text,
                    env_overrides=child_env,
                    row=row,
                    score=candidate_score,
                    feature_signature=feature_signature(child_states),
                )
            )
            beam = prune_beam(beam, args.beam_width)
        if acceptable and improved:
            current_best = row
            current_best_score = candidate_score
            print(f"[iter {iteration}] kept: val_bpb={row.val_bpb:.8f} composite={candidate_score.composite:.8f}")
        else:
            restore_file(target_file, parent.file_text)
            if row.status == "keep" and not within_artifact_budget:
                print(
                    f"[iter {iteration}] reverted: artifact_bytes={row.artifact_bytes} "
                    f"limit={args.artifact_limit_bytes} val_bpb={row.val_bpb:.8f}"
                )
            else:
                print(
                    f"[iter {iteration}] reverted: status={row.status} val_bpb={row.val_bpb:.8f} "
                    f"composite={candidate_score.composite:.8f}"
                )

    restore_file(target_file, beam[0].file_text)
    print("loop_complete")
    if beam:
        print("beam:")
        for idx, candidate in enumerate(prune_beam(list(beam), args.beam_width), start=1):
            score_text = f"{candidate.score.composite:.8f}" if candidate.score is not None else "n/a"
            row_text = f"{candidate.row.val_bpb:.8f}" if candidate.row is not None else "n/a"
            print(f"  {idx}. {candidate.label} val_bpb={row_text} composite={score_text} stack={candidate.feature_signature}")
    if current_best is None:
        print("best_local: none")
    else:
        print(f"best_local: {current_best.val_bpb:.8f} ({current_best.description})")
        if current_best_score is not None:
            print(f"best_local_score: {current_best_score.composite:.8f}")
    if best_env_overrides:
        print(f"best_env_path: {args.best_env_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
