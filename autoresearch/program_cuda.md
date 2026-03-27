# Parameter Golf Autoresearch Program (CUDA)

This is an autoresearch-style loop for [`train_gpt.py`](/Users/matthewzhao/workspace/parameter-golf/train_gpt.py).

## Objective

Train the best language model that fits in a 16MB artifact and trains in under 10 minutes on 8xH100s, evaluated by compression on the FineWeb validation set in a tokenizer-agnostic bits-per-byte metric.

This challenge is inspired by NanoGPT Speedrunning, but the target is different: optimize for parameter-constrained quality instead of time-to-loss. You can think of it as an L(N) optimization problem. Everything is fair game inside the training script as long as the resulting submission remains reproducible, self-contained, and aligned with the challenge rules.

Promising directions include:

- test-time compute and test-time training
- aggressive parameter tying
- depth recurrence
- low-rank training
- quantization-aware or low-precision training
- bitnets or other novel compression-friendly parameterizations
- tokenizer changes if they are handled correctly
- long-context or more efficient evaluation schemes
- systems ideas such as megakernels, if they preserve the spirit of the challenge

## Prior Art

The current public frontier already includes strong results in these directions:

- Muon WD + 10 layer: residual mixing, spectral embedding init, and previous optimizer wins
- Sliding window evaluation
- LoRA-based test-time training
- longer sequence lengths such as 2048 and 4096
- mixed precision / more aggressive quantization
- FP16 tied embeddings with tuned LR and warmdown
- the naive 9 layer baseline

Do not waste cycles merely reproducing these ideas without a concrete reason to believe your implementation is materially different or combinatorially stronger.

## Research Bias

Prioritize these directions unless evidence strongly points elsewhere:

- new forms of test-time compute beyond the existing LoRA TTT approach
- compression schemes, especially novel tokenizer designs, while being careful not to game the metric or exploit accounting bugs
- depth-recurrent transformer variants or other recurrence that improves effective depth per parameter

Treat these as first-class hypotheses, not side quests.

## Scope

- Modify only [`train_gpt.py`](/Users/matthewzhao/workspace/parameter-golf/train_gpt.py).
- Do not modify dataset export code or the evaluation harness outside the training script.
- Treat [`train_gpt_mlx.py`](/Users/matthewzhao/workspace/parameter-golf/train_gpt_mlx.py) as out of scope for this branch.

## Setup

1. Create a dedicated branch such as `autoresearch/cuda-YYYYMMDD`.
2. Confirm CUDA data paths exist and a single-GPU smoke run works.
3. Initialize [`autoresearch/results.tsv`](/Users/matthewzhao/workspace/parameter-golf/autoresearch/results.tsv) via the wrapper if it is absent.
4. First experiment should be the unmodified baseline.

## Run Command

Use the wrapper so every run is logged consistently:

```bash
python3 autoresearch/run_experiment.py \
  --backend pytorch \
  --description "baseline" \
  --env DATA_PATH=./data/datasets/fineweb10B_sp1024 \
  --env TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
  --env VOCAB_SIZE=1024
```

The wrapper redirects all training output to `autoresearch/logs/<run_id>.log` and appends a TSV row to `autoresearch/results.tsv`.

## Optimization Target

- Primary metric: lowest challenge-valid `val_bpb`.
- The wrapper prefers `final_int8_ttt_lora` if present, otherwise `final_int8_zlib_roundtrip_exact`.
- Respect the 16MB artifact limit and the 10 minute 8xH100 training budget.
- The wrapper records artifact bytes when the training script prints them.

## Loop

1. Inspect the current branch and current best row in `autoresearch/results.tsv`.
2. Make one concrete change in [`train_gpt.py`](/Users/matthewzhao/workspace/parameter-golf/train_gpt.py).
3. Commit the change.
4. Run one experiment with a short description.
5. If `val_bpb` improves, keep the commit. If it regresses or crashes, revert to the previous good commit.
6. Continue without pausing.

## Notes

- Prefer small, legible changes over large speculative rewrites unless the gain justifies the complexity.
- Optimize toward the real challenge objective, not just local single-run convenience.
- When exploring tokenizer changes or evaluation-time compute, maintain strict correctness. Any gain that depends on a metric bug or an accounting loophole is invalid.
- Read the existing record READMEs before pursuing an idea that overlaps known submissions.
- Do not let logs flood the terminal; always use the wrapper.
