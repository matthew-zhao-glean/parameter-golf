# Autoresearch Wrapper

This directory adds a small autoresearch-style harness around the existing Parameter Golf entrypoints:

- [`train_gpt.py`](/Users/matthewzhao/workspace/parameter-golf/train_gpt.py) for CUDA / PyTorch
- [`train_gpt_mlx.py`](/Users/matthewzhao/workspace/parameter-golf/train_gpt_mlx.py) for Apple Silicon / MLX

## Challenge Objective

The target is the actual Parameter Golf objective: train the best language model that fits in a 16MB artifact and trains in under 10 minutes on 8xH100s, evaluated by compression on the FineWeb validation set with a tokenizer-agnostic bits-per-byte metric.

This is closer to an L(N) optimization problem than a standard speedrun. Good agent prompts should explicitly steer toward parameter-efficient modeling, compression-aware design, and reproducible challenge-valid improvements.

## Current Frontier

At the time of writing, public submissions have already explored:

- Muon WD + 10 layer with spectral embedding init and residual mixing
- sliding-window evaluation
- LoRA test-time training
- longer sequence lengths such as 2048 and 4096
- mixed-precision quantization schemes
- FP16 tied embeddings with tuned optimizer schedules

If you use this harness with an autonomous agent, encode both prior art and current hypotheses in the prompt so the loop spends time on genuinely new directions.

## Files

- [`autoresearch/run_experiment.py`](/Users/matthewzhao/workspace/parameter-golf/autoresearch/run_experiment.py): launches one experiment, redirects logs, parses final metrics, appends a TSV row.
- [`autoresearch/run_loop.py`](/Users/matthewzhao/workspace/parameter-golf/autoresearch/run_loop.py): controller that calls an agent, applies one edit, runs one experiment, and keeps or reverts the target file.
- [`autoresearch/program_cuda.md`](/Users/matthewzhao/workspace/parameter-golf/autoresearch/program_cuda.md): agent instructions for the CUDA path.
- [`autoresearch/program_mlx.md`](/Users/matthewzhao/workspace/parameter-golf/autoresearch/program_mlx.md): agent instructions for the MLX path.
- [`autoresearch/agent_output.schema.json`](/Users/matthewzhao/workspace/parameter-golf/autoresearch/agent_output.schema.json): JSON schema for agent summaries returned to the controller.
- `autoresearch/results.tsv`: created on first run.
- `autoresearch/logs/`: created on first run.

## Quick Start

CUDA baseline:

```bash
python3 autoresearch/run_experiment.py \
  --backend pytorch \
  --description "baseline" \
  --env DATA_PATH=./data/datasets/fineweb10B_sp1024 \
  --env TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
  --env VOCAB_SIZE=1024
```

MLX baseline:

```bash
python3 autoresearch/run_experiment.py \
  --backend mlx \
  --profile local-mlx \
  --description "baseline" \
  --env DATA_PATH=./data/datasets/fineweb10B_sp1024 \
  --env TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
  --env VOCAB_SIZE=1024
```

`local-mlx` is the recommended preset for laptop filtering. It uses a smaller train budget and `VAL_MAX_BATCHES=16` so the validation pass is fast enough for iterative work.

Autonomous MLX loop:

```bash
python3 autoresearch/run_loop.py \
  --backend mlx \
  --profile local-mlx \
  --iterations 3 \
  --experiment-env DATA_PATH=./data/datasets/fineweb10B_sp1024 \
  --experiment-env TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
  --experiment-env VOCAB_SIZE=1024
```

This will:

- ask `codex exec` to make one bounded edit to [`train_gpt_mlx.py`](/Users/matthewzhao/workspace/parameter-golf/train_gpt_mlx.py)
- run an env-only hyperparameter mutation every third iteration by default
- run the local proxy experiment through `run_experiment.py`
- keep the edit only if the score improves beyond the configured threshold
- save per-iteration prompts, agent output, run stdout, and decisions under `autoresearch/loop_logs/`

The loop persists accepted env-only tuning overrides in [`autoresearch/best_env_mlx_local-mlx.json`](/Users/matthewzhao/workspace/parameter-golf/autoresearch/best_env_mlx_local-mlx.json), so later runs continue from the best accepted local tuning state instead of resetting to the original profile every time.

MLX runs now also emit a diagnostics JSON alongside the model artifacts. The loop feeds a compact summary of the current best diagnostics back into the next agent prompt so it can target specific failure modes instead of only optimizing scalar `val_bpb`.

## TSV Format

`results.tsv` is tab-separated with these columns:

```text
timestamp commit backend script run_id metric_name val_bpb artifact_bytes status description log_path
```

The wrapper marks a run as `crash` when it cannot parse a final metric.

## Relationship to karpathy/autoresearch

This keeps the same core pattern as `karpathy/autoresearch`: edit one training file, run a fixed experiment, redirect logs, parse the final metric, and keep or discard changes based on the result. It does not attempt to fully automate the research loop by itself; it gives you the harness and the program files so an agent can drive the loop cleanly.
