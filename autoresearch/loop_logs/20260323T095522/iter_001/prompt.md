You are running one iteration of an autoresearch loop in the Parameter Golf repository.

Read and follow this program prompt exactly:

# Parameter Golf Autoresearch Program (MLX)

This is an autoresearch-style loop for [`train_gpt_mlx.py`](/Users/matthewzhao/workspace/parameter-golf/train_gpt_mlx.py).

## Objective

Train the best language model that fits in a 16MB artifact and trains in under 10 minutes on 8xH100s, evaluated by compression on the FineWeb validation set in a tokenizer-agnostic bits-per-byte metric.

This challenge is inspired by NanoGPT Speedrunning, but the target is different: optimize for parameter-constrained quality instead of time-to-loss. You can think of it as an L(N) optimization problem. Use the MLX path for fast local iteration, but keep the real competition target in mind when judging ideas.

Promising directions include:

- test-time compute and test-time training
- aggressive parameter tying
- depth recurrence
- low-rank training
- quantization-aware or low-precision training
- bitnets or other compression-friendly parameterizations
- tokenizer changes if they are handled correctly
- long-context or more efficient evaluation schemes

## Prior Art

The current public frontier already includes strong results in these directions:

- Muon WD + 10 layer: residual mixing, spectral embedding init, and previous optimizer wins
- Sliding window evaluation
- LoRA-based test-time training
- longer sequence lengths such as 2048 and 4096
- mixed precision / more aggressive quantization
- FP16 tied embeddings with tuned LR and warmdown
- the naive 9 layer baseline

One especially important current SOTA stack combines:

- per-row int6 quantization with strong compression
- larger MLP expansion enabled by compression savings
- lightweight lexical/bigram features near the embedding layer
- orthogonal initialization and scaled output projections
- Muon plus weight decay chosen partly to improve quantization behavior
- stochastic weight averaging to smooth the final quantized model

Treat this as high-value inspiration, especially for compression-aware training and cheap lexical features, but do not merely clone it. Favor adjacent or more principled variants over direct imitation.

Do not waste cycles merely reproducing these ideas without a concrete reason to believe your implementation is materially different or combinatorially stronger.

## Research Bias

Prioritize these directions unless evidence strongly points elsewhere:

- new forms of test-time compute beyond the existing LoRA TTT approach
- compression schemes, especially novel tokenizer designs, while being careful not to game the metric or exploit accounting bugs
- depth-recurrent transformer variants or other recurrence that improves effective depth per parameter

Use MLX as a cheap filter for these ideas, but remember that the final target environment is 8xH100 CUDA.

For local iteration on a laptop, prefer the wrapper's `local-mlx` profile. It reduces train budget and caps validation batches so runs complete quickly enough to compare ideas.

## Exploration Rule

Do not get trapped in a local minimum around one idea family.

- If the last two attempts were recurrence-focused, the next attempt must come from a different family.
- Strongly prefer rotating across these families: `test_time_compute`, `compression_tokenizer`, `optimizer_schedule`, `architecture_non_recurrent`, `evaluation`, `recurrence`.
- Incremental tweaks to an already-winning mechanism are lower priority than exploring a new mechanism with comparable upside.
- Recurrence refinements are allowed only when fixing a concrete bug or when the controller explicitly permits that family.

## Research Step

Before proposing an edit, do a brief literature and prior-art pass.

- Always inspect relevant local `records/` READMEs or current loop history first.
- If web search is available, use it selectively for adjacent ideas, especially for `compression_tokenizer`, `test_time_compute`, and unusual architecture proposals.
- Prefer a short targeted search over a broad unfocused survey.
- In your final structured output, report what you checked and how it affected the proposed idea.

## Diagnostics

Use the controller-provided diagnostics summary from the current best run.

- Treat the diagnostics as a failure profile, not just extra metadata.
- Prefer ideas that target one or two concrete weak buckets rather than generic changes with no linkage to observed errors.
- Examples of useful targets include long-context position buckets, token-class weaknesses, high-entropy tokens, repeat/copy behavior, or byte-length/tokenizer fragmentation effects.

## Scope

- Modify only [`train_gpt_mlx.py`](/Users/matthewzhao/workspace/parameter-golf/train_gpt_mlx.py).
- Do not edit the CUDA training path while running an MLX branch.
- Assume Apple Silicon with MLX installed.
- Do not modify diagnostics, diagnostics logging, metric-reporting lines, or wrapper-visible output formats inside [`train_gpt_mlx.py`](/Users/matthewzhao/workspace/parameter-golf/train_gpt_mlx.py).

## Setup

1. Create a dedicated branch such as `autoresearch/mlx-YYYYMMDD`.
2. Confirm the local FineWeb cache and tokenizer exist.
3. Initialize [`autoresearch/results.tsv`](/Users/matthewzhao/workspace/parameter-golf/autoresearch/results.tsv) via the wrapper if it is absent.
4. First experiment should be the unmodified baseline.

## Run Command

```bash
python3 autoresearch/run_experiment.py \
  --backend mlx \
  --profile local-mlx \
  --description "baseline" \
  --env DATA_PATH=./data/datasets/fineweb10B_sp1024 \
  --env TOKENIZER_PATH=./data/tokenizers/fineweb_1024_bpe.model \
  --env VOCAB_SIZE=1024
```

The wrapper redirects all training output to `autoresearch/logs/<run_id>.log` and appends a TSV row to `autoresearch/results.tsv`.

## Optimization Target

- Primary metric: lowest challenge-valid `val_bpb`.
- The wrapper reads `final_int8_zlib_roundtrip_exact` from the MLX logs.
- Artifact bytes are computed as quantized model bytes plus the current script size.
- Keep the real 16MB artifact target and 10 minute 8xH100 constraint in mind, even when using MLX as a proxy environment.

## Loop

1. Inspect the current best row in `autoresearch/results.tsv`.
2. Make one concrete change in [`train_gpt_mlx.py`](/Users/matthewzhao/workspace/parameter-golf/train_gpt_mlx.py).
3. Commit the change.
4. Run one experiment with a short description.
5. Keep only improvements or simplifications worth preserving.
6. Continue without pausing.

## Notes

- MLX compile and memory behavior matter; respect the smaller-memory design of the current script.
- Prefer bounded changes to batch sizing, architecture, optimizer splits, and warmup behavior.
- When exploring tokenizer changes or evaluation-time compute, maintain strict correctness. Any gain that depends on a metric bug or an accounting loophole is invalid.
- Read the existing record READMEs before pursuing an idea that overlaps known submissions.


Controller context:
- Target file to edit: train_gpt_mlx.py
- Backend: mlx
- Experiment profile: local-mlx
- Iteration: 1/6
- Current best local result: val_bpb=1.87187435 description=loop:loop:prevtok_cache_eval256 artifact_bytes=7307078.

Recent local results:
- 2026-03-23T09:27:53+00:00 desc=loop:tune_warmdown_iters_1500 val_bpb=1.994625 status=keep artifact=7026016
- 2026-03-23T10:54:38+00:00 desc=loop:loop:recent_copy_attn4r16 val_bpb=1.931056 status=keep artifact=7360956
- 2026-03-23T12:08:42+00:00 desc=loop:tune_scalar_lr_0p049002 val_bpb=1.920865 status=keep artifact=7302529
- 2026-03-23T13:15:22+00:00 desc=loop:loop:prevtok_cache_eval256 val_bpb=1.871874 status=keep artifact=7307078
- 2026-03-23T14:39:20+00:00 desc=loop:tune_muon_momentum_warmup_steps_625 val_bpb=1.873141 status=keep artifact=7292407

Prior loop attempts:
- family=architecture_non_recurrent desc=loop:loop:feat_skip_router decision=revert status=keep val_bpb=1.924422 hypothesis=The current MLX model uses fixed tokenizer metadata near the embedding layer and LM head, but decoder skip routing is still driven only by hidden-state similarity. Adding a zero-init token-feature-conditioned term to the skip gate should let continuation, byte, and other fragmented tokens preserve lower-level lexical information through the encoder-decoder bridge, improving tokenizer-agnostic BPB with negligible artifact and train-cost impact. diagnostics=boundary_context:boundary_context avg_bpb=66637134.267; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_warmdown_iters_1500 decision=revert status=keep val_bpb=1.994921 hypothesis=Mutate WARMDOWN_ITERS from 1200 to 1500 to improve local proxy optimization dynamics without changing the architecture. diagnostics=boundary_context:boundary_context avg_bpb=69116448.674; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=test_time_compute desc=loop:loop:mscache_eval8x256 decision=revert status=keep val_bpb=1.931649 hypothesis=The prior unigram recent-token cache likely helps because FineWeb has both bursty very-local repeats and longer within-document lexical reuse. Mixing a short and long cache, then gating cache strength by the base model's uncertainty and the cache distribution's concentration, should keep the copy boost when repetition is real while reducing the over-copying risk of an always-on cache. diagnostics=boundary_context:boundary_context avg_bpb=66634363.419; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, .”; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_scalar_lr_0p049002 decision=revert status=keep val_bpb=1.921715 hypothesis=Mutate SCALAR_LR from 0.045796 to 0.049002 to improve local proxy optimization dynamics without changing the architecture. diagnostics=boundary_context:boundary_context avg_bpb=66533565.756; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=architecture_non_recurrent desc=loop:loop:bigram_logit_rank16 decision=revert status=keep val_bpb=1.923737 hypothesis=A zero-init low-rank bigram logit head should cheaply capture next-token transition structure that the recent eval cache exposed as useful, especially around punctuation, quotes, and tokenizer-boundary continuations. Because it is trained jointly and lives inside the artifact, it may retain the local-copy benefit while avoiding the over-copying regressions seen in the stronger eval-cache variants. diagnostics=boundary_context:boundary_context avg_bpb=66596141.325; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, .”; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_muon_momentum_warmup_steps_625 decision=revert status=keep val_bpb=1.925779 hypothesis=Mutate MUON_MOMENTUM_WARMUP_STEPS from 500 to 625 to improve local proxy optimization dynamics without changing the architecture. diagnostics=boundary_context:boundary_context avg_bpb=66687353.096; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=architecture_non_recurrent desc=loop:loop:recent_copy_feat4 decision=revert status=missing_diagnostics val_bpb=0.000000 hypothesis=A zero-init recent-token copy bias over the last 4 positions should internalize some of the gain from the strong eval-only recent-cache experiment while keeping train/eval behavior consistent and artifact cost negligible. Conditioning the copy strength on fixed token features should help punctuation, quotes, and continuation pieces benefit from short-range lexical reuse without needing a full cache distribution. crash_excerpt=Traceback (most recent call last): | ValueError: [reshape] Cannot reshape array of size 1024 into shape (8192,1).
- family=optimizer_schedule desc=loop:tune_warmdown_iters_1500 decision=revert status=keep val_bpb=1.994625 hypothesis=Mutate WARMDOWN_ITERS from 1200 to 1500 to improve local proxy optimization dynamics without changing the architecture. diagnostics=boundary_context:boundary_context avg_bpb=69093173.892; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=architecture_non_recurrent desc=loop:loop:recent_copy_attn4r16 decision=revert status=keep val_bpb=1.931056 hypothesis=FineWeb has bursty local repetition that the best eval-only recent-token cache already exposed, but the current model only has fixed previous-token shifts and a bigram-style lexical bias. A tiny trained recent-copy attention path over the last 4 token embeddings should let the model internalize short-range copy/reuse behavior for punctuation, quotes, and fragmented continuation pieces without needing eval-only machinery or many extra parameters. diagnostics=boundary_context:boundary_context avg_bpb=66869339.355; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_scalar_lr_0p049002 decision=revert status=keep val_bpb=1.920865 hypothesis=Mutate SCALAR_LR from 0.045796 to 0.049002 to improve local proxy optimization dynamics without changing the architecture. diagnostics=boundary_context:boundary_context avg_bpb=66503571.369; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, .”; avg_entropy=0.000
- family=test_time_compute desc=loop:loop:prevtok_cache_eval256 decision=keep status=keep val_bpb=1.871874 hypothesis=The earlier unigram recent-cache win suggests FineWeb validation has exploitable short-range lexical reuse. Conditioning the eval-time cache on the previous token should specifically help punctuation, quotes, and continuation pieces where next-token choice is highly predecessor-dependent, while avoiding some of the over-copy behavior of a plain unigram cache. diagnostics=boundary_context:boundary_context avg_bpb=66654920.888; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_muon_momentum_warmup_steps_625 decision=keep status=keep val_bpb=1.873141 hypothesis=Mutate MUON_MOMENTUM_WARMUP_STEPS from 500 to 625 to improve local proxy optimization dynamics without changing the architecture. diagnostics=boundary_context:boundary_context avg_bpb=66715487.375; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000

Family constraint:
No family is blocked this iteration, but prefer exploration over local hill-climbing.

Current best diagnostics:
boundary_context:boundary_context avg_bpb=66654920.888; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000

Instructions for this iteration:
1. Inspect the target file, current results, and local prior-art notes before deciding on a change.
2. If search is available, do a short targeted literature search for the chosen idea family before editing.
3. Make exactly one coherent improvement attempt in the target file.
4. Do not run training yourself. The controller will run the experiment after you finish editing.
5. Do not modify files outside the target file.
6. Do not edit the autoresearch scripts or prompt files.
7. Use the diagnostics to target a concrete weakness when possible instead of only optimizing the aggregate score.
8. Keep the change bounded and explain why it is novel relative to existing prior art.
9. Avoid repeating prior failed ideas unless you are explicitly fixing the failure mode and can state how.
10. Your chosen `idea_family` must respect the family constraint.

Your final response must match the JSON schema. Use a short TSV-safe `description` for this experiment and fill in `research_summary` plus `research_queries`.
