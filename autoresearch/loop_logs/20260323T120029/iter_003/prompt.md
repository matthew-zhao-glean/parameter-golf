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
- Iteration: 3/6
- Current best local result: val_bpb=1.86428280 description=loop:loop:cache_featmix_gate artifact_bytes=7292055.

Recent local results:
- 2026-03-23T18:06:36+00:00 desc=loop:tune_scalar_lr_0p049002 val_bpb=1.870234 status=keep artifact=7292778
- 2026-03-23T18:25:36+00:00 desc=loop:loop:cache_featmix_gate val_bpb=1.864283 status=keep artifact=7292055
- 2026-03-23T18:41:49+00:00 desc=loop:tune_muon_momentum_warmup_steps_781 val_bpb=1.869581 status=keep artifact=7281485
- 2026-03-23T19:20:26+00:00 desc=loop:loop:prevtok_class_backoff val_bpb=1.886405 status=keep artifact=7285675
- 2026-03-23T19:36:37+00:00 desc=loop:tune_warmdown_iters_1500 val_bpb=1.924498 status=keep artifact=7012060

Prior loop attempts:
- family=architecture_non_recurrent desc=loop:loop:recent_copy_attn4r16 decision=revert status=keep val_bpb=1.931056 hypothesis=FineWeb has bursty local repetition that the best eval-only recent-token cache already exposed, but the current model only has fixed previous-token shifts and a bigram-style lexical bias. A tiny trained recent-copy attention path over the last 4 token embeddings should let the model internalize short-range copy/reuse behavior for punctuation, quotes, and fragmented continuation pieces without needing eval-only machinery or many extra parameters. diagnostics=boundary_context:boundary_context avg_bpb=66869339.355; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_scalar_lr_0p049002 decision=revert status=keep val_bpb=1.920865 hypothesis=Mutate SCALAR_LR from 0.045796 to 0.049002 to improve local proxy optimization dynamics without changing the architecture. diagnostics=boundary_context:boundary_context avg_bpb=66503571.369; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, .”; avg_entropy=0.000
- family=test_time_compute desc=loop:loop:prevtok_cache_eval256 decision=keep status=keep val_bpb=1.871874 hypothesis=The earlier unigram recent-cache win suggests FineWeb validation has exploitable short-range lexical reuse. Conditioning the eval-time cache on the previous token should specifically help punctuation, quotes, and continuation pieces where next-token choice is highly predecessor-dependent, while avoiding some of the over-copy behavior of a plain unigram cache. diagnostics=boundary_context:boundary_context avg_bpb=66654920.888; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_muon_momentum_warmup_steps_625 decision=keep status=keep val_bpb=1.873141 hypothesis=Mutate MUON_MOMENTUM_WARMUP_STEPS from 500 to 625 to improve local proxy optimization dynamics without changing the architecture. diagnostics=boundary_context:boundary_context avg_bpb=66715487.375; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=evaluation desc=loop:loop:cache_absdisc_backoff decision=revert status=keep val_bpb=1.901006 hypothesis=The current eval-time previous-token cache uses raw conditional frequencies, which likely helps exact repeats but can over-copy on sparse punctuation and continuation transitions. Replacing that with an absolute-discount backoff estimate should preserve the strong local-copy signal while shrinking unreliable counts toward the row-local unigram history, improving challenge-valid BPB on the hard boundary-sensitive buckets. diagnostics=boundary_context:boundary_context avg_bpb=66706452.072; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_warmdown_iters_1500 decision=revert status=keep val_bpb=1.924825 hypothesis=Mutate WARMDOWN_ITERS from 1200 to 1500 to improve local proxy optimization dynamics without changing the architecture. diagnostics=boundary_context:boundary_context avg_bpb=69140934.116; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=test_time_compute desc=loop:loop:prevtok_trigram_backoff decision=revert status=keep val_bpb=1.870202 hypothesis=The current best MLX run shows strong benefit from a previous-token cache, which suggests FineWeb validation has exploitable short-range lexical reuse. Extending that cache to a recent two-token context with conservative backoff should better target boundary-sensitive punctuation, quote closures, and continuation pieces like "ov" while avoiding the brittle sparse-count behavior that hurt the absolute-discount attempt. diagnostics=boundary_context:boundary_context avg_bpb=66662323.322; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_scalar_lr_0p049002 decision=keep status=keep val_bpb=1.870234 hypothesis=Mutate SCALAR_LR from 0.045796 to 0.049002 to improve local proxy optimization dynamics without changing the architecture. diagnostics=boundary_context:boundary_context avg_bpb=66559310.312; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=evaluation desc=loop:loop:cache_featmix_gate decision=revert status=keep val_bpb=1.864283 hypothesis=The current prev-token cache likely helps exactly the boundary-sensitive tokens called out by diagnostics, but a uniform interpolation weight is too blunt. Increasing cache trust and relaxing the count threshold only for punctuation, boundary, and continuation tokens should preserve gains on bursty local reuse while reducing over-copy on ordinary alphabetic tokens. diagnostics=boundary_context:boundary_context avg_bpb=66524860.898; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, .”; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_muon_momentum_warmup_steps_781 decision=keep status=keep val_bpb=1.869581 hypothesis=Mutate MUON_MOMENTUM_WARMUP_STEPS from 625 to 781 to improve local proxy optimization dynamics without changing the architecture. diagnostics=boundary_context:boundary_context avg_bpb=66548702.623; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=test_time_compute desc=loop:loop:prevtok_class_backoff decision=revert status=keep val_bpb=1.886405 hypothesis=The current previous-token cache is strong when the exact predecessor repeats, but boundary-sensitive punctuation and continuation contexts are often too sparse for raw per-token counts. Backing the cache off through a tiny tokenizer-derived class of the previous token should let rare quote/punctuation/continuation contexts borrow local evidence without reverting to the over-aggressive exact-count behavior that hurt other cache variants. diagnostics=boundary_context:boundary_context avg_bpb=66592888.224; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_warmdown_iters_1500 decision=revert status=keep val_bpb=1.924498 hypothesis=Mutate WARMDOWN_ITERS from 1200 to 1500 to improve local proxy optimization dynamics without changing the architecture. diagnostics=boundary_context:boundary_context avg_bpb=69111012.893; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000

Family constraint:
No family is blocked this iteration, but prefer exploration over local hill-climbing.

Current best diagnostics:
boundary_context:boundary_context avg_bpb=66524860.898; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, .”; avg_entropy=0.000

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
