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
- When concrete hard examples are available, use them to reason about the exact local contexts and token transitions the model is still missing.

## Ablation Compatibility

When you add a substantial new mechanism, prefer to make it ablation-friendly.

- If practical, put the mechanism behind a small env-controlled gate or toggle so the controller can test it in isolation later.
- Prefer zero-init residual paths, scalar gates, or simple `ENABLE_*` switches over hard-wiring a feature that cannot be disabled.
- Do not spend many lines on toggle plumbing for a tiny tweak, but major additions should usually be easy to disable.
- When proposing a mechanism, consider whether it is likely to interact nonlinearly with the current stack and make it removable if so.

## Scope

- Modify only [`train_gpt_mlx.py`](/Users/matthewzhao/workspace/parameter-golf/train_gpt_mlx.py).
- Do not edit the CUDA training path while running an MLX branch.
- Assume Apple Silicon with MLX installed.
- Do not modify diagnostics, hard-example extraction, feature-toggle plumbing, early-pruning logic, diagnostics logging, metric-reporting lines, or wrapper-visible output formats inside [`train_gpt_mlx.py`](/Users/matthewzhao/workspace/parameter-golf/train_gpt_mlx.py).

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
- Iteration: 1/8
- Current best local result: val_bpb=1.84435139 description=loop:tune_scalar_lr_0p052432 artifact_bytes=7287746.

Recent local results:
- 2026-03-24T04:41:28+00:00 desc=loop:tune_qk_gain_init_1p75 val_bpb=1.844965 status=keep artifact=7297689
- 2026-03-24T05:01:14+00:00 desc=loop:loop:edge_nextbyte_transition val_bpb=1.845488 status=keep artifact=7298789
- 2026-03-24T05:40:38+00:00 desc=loop:tune_logit_softcap_24 val_bpb=1.848910 status=keep artifact=7309425
- 2026-03-24T06:00:12+00:00 desc=loop:loop:edge_pair_compose val_bpb=1.847217 status=keep artifact=7299988
- 2026-03-24T06:22:28+00:00 desc=loop:tune_muon_backend_steps_8 val_bpb=1.847202 status=keep artifact=7338337

Prior loop attempts:
- family=compression_tokenizer desc=loop:loop:quote_frag_meta decision=revert status=keep val_bpb=1.849683 hypothesis=The current tokenizer metadata is still too coarse for the hardest boundary-sensitive pieces. Adding fixed features for quote-like tokens, dot/repeated-punctuation pieces, all-punctuation tokens, and short lowercase continuation fragments should let the existing metadata adapters and bilinear logit path target tokens like `..`, `”`, `▁“`, and `ov` more directly, improving BPB with negligible train-time and artifact overhead. diagnostics=boundary_context:boundary_context avg_bpb=66992101.525; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_qk_gain_init_1p75 decision=revert status=keep val_bpb=1.846530 hypothesis=Mutate QK_GAIN_INIT from 1.5 to 1.75 to improve local proxy optimization dynamics without changing the architecture. diagnostics=boundary_context:boundary_context avg_bpb=66791574.750; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=test_time_compute desc=loop:loop:surprisal_cache_selective decision=revert status=keep val_bpb=1.844519 hypothesis=The current continuous cache spends equal budget on many easy recent states, which likely pushes out the rarer punctuation/fragment contexts highlighted by diagnostics. Preserving a small exact recency tail while reusing the remaining cache slots for earlier high-surprisal states should improve retrieval of hard boundary tokens without fully giving up the short-range reuse that already works. diagnostics=boundary_context:boundary_context avg_bpb=66618148.575; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_logit_softcap_24 decision=revert status=keep val_bpb=1.848097 hypothesis=Mutate LOGIT_SOFTCAP from 30.0 to 24 to improve local proxy optimization dynamics without changing the architecture. diagnostics=boundary_context:boundary_context avg_bpb=66830915.257; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=compression_tokenizer desc=loop:loop:edge_byte_adapter12 decision=keep status=keep val_bpb=1.845364 hypothesis=Boundary-sensitive punctuation and quote pieces are often distinguished by edge bytes, while short continuation fragments like `ov` share useful prefix/suffix byte regularities with related subwords. A zero-init low-rank edge-byte adapter should let the model exploit those regularities with much less brittleness than manual quote/dot buckets, improving the diagnostics buckets that currently dominate error. diagnostics=boundary_context:boundary_context avg_bpb=66634011.329; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_muon_backend_steps_8 decision=revert status=keep val_bpb=1.846808 hypothesis=Mutate MUON_BACKEND_STEPS from 5 to 8 to improve local proxy optimization dynamics without changing the architecture. diagnostics=boundary_context:boundary_context avg_bpb=66822209.580; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=architecture_non_recurrent desc=loop:loop:edge_logit_bilinear decision=revert status=keep val_bpb=1.844809 hypothesis=The current byte-edge path only nudges hidden states, so hard boundary fragments may lose that signal by the tied output projection. A tiny zero-init bilinear that maps current+previous edge features directly into edge-aware logit bias should target punctuation and continuation fragments more precisely, improving the boundary-context bucket with minimal parameter and compression cost. diagnostics=boundary_context:boundary_context avg_bpb=66613514.407; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, .”; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_qk_gain_init_1p75 decision=keep status=keep val_bpb=1.844965 hypothesis=Mutate QK_GAIN_INIT from 1.5 to 1.75 to improve local proxy optimization dynamics without changing the architecture. diagnostics=boundary_context:boundary_context avg_bpb=66732945.483; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=compression_tokenizer desc=loop:loop:edge_nextbyte_transition decision=keep status=keep val_bpb=1.845488 hypothesis=The remaining hard cases look like cross-token boundary transitions: punctuation followed by quotes, repeated dots, and short continuation fragments. A tiny zero-init bias from the current token's last-byte embedding into candidate tokens' first-byte embeddings should model exactly those transitions more directly than the existing independent edge adapters, improving the `boundary_context` bucket with minimal parameter and artifact cost. diagnostics=boundary_context:boundary_context avg_bpb=66733390.891; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_logit_softcap_24 decision=revert status=keep val_bpb=1.848910 hypothesis=Mutate LOGIT_SOFTCAP from 30.0 to 24 to improve local proxy optimization dynamics without changing the architecture. diagnostics=boundary_context:boundary_context avg_bpb=67027183.298; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=compression_tokenizer desc=loop:loop:edge_pair_compose decision=revert status=keep val_bpb=1.847217 hypothesis=The current boundary path only sees one byte on each side, which is too coarse for the dominant hard cases in diagnostics (`..`, `”`, `▁“`, `ov`). Composing first+second and penultimate+last byte embeddings should let the tiny edge adapter distinguish short punctuation and continuation fragments much more precisely, improving the `boundary_context` bucket with only a small parameter increase. diagnostics=boundary_context:boundary_context avg_bpb=66842633.570; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_muon_backend_steps_8 decision=revert status=keep val_bpb=1.847202 hypothesis=Mutate MUON_BACKEND_STEPS from 5 to 8 to improve local proxy optimization dynamics without changing the architecture. diagnostics=boundary_context:boundary_context avg_bpb=66914479.175; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000

Family constraint:
No family is blocked this iteration, but prefer exploration over local hill-climbing.

Current best diagnostics:
boundary_context:boundary_context avg_bpb=66604401.027; byte_token:byte_token avg_bpb=0.000; digit_feature:has_digit avg_bpb=0.000; prev_equals_target:prev_eq avg_bpb=0.000; alpha_feature:no_alpha avg_bpb=0.000; hard_tokens=.., ”, ▁“, ov; avg_entropy=0.000

Current active feature stack:
- decoder_recurrence: on (1) :: Shared decoder-tail recurrence
- shift_mix: on (1) :: Causal hidden-state shift mixing
- embed_shift: on (1) :: Previous-embedding lexical shortcut
- skip_gates: on (1) :: Token-conditioned encoder/decoder skip routing
- token_features: on (1) :: Input-side tokenizer metadata features
- output_token_features: on (1) :: Output-side token metadata projection
- logit_token_features: on (1) :: Metadata-conditioned logit biases
- context_token_logits: on (1) :: Context-conditioned token logit adapter
- prev_token_cache: on (1) :: Eval-time symbolic previous-token cache
- continuous_cache: on (1) :: Eval-time continuous hidden-state cache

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
11. If you add a substantial new mechanism, prefer to make it ablation-friendly via a small env-controlled toggle or zero-init gate when practical.

Your final response must match the JSON schema. Use a short TSV-safe `description` for this experiment and fill in `research_summary` plus `research_queries`.
