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

## Current Plateau Guidance

The current local search has already found many small architectural wins. If the incumbent is stuck in roughly the `1.84-1.87` local-MLX band, prefer high-leverage adjacent ideas over more tiny local refinements.

Prioritize these near-frontier moves:

- very small but proven activation changes, especially `LeakyReLU(slope=0.5)^2` as a replacement or toggleable variant of `relu^2`
- eval-time methods, since recent local gains have been disproportionately driven by cache / evaluation logic rather than by deeper architectural tweaks
- lightweight score-first test-time adaptation proxies that preserve legality of scoring and can act as a local filter before any full CUDA implementation
- compression-aware changes that may slightly worsen local proxy loss but improve artifact headroom or compatibility with stronger quantization / compression later
- larger MLP expansion only when paired with a plausible artifact-budget story

De-prioritize these unless diagnostics or prior-art review strongly justify them:

- more tiny recurrence-gate tweaks
- more small skip-routing tweaks
- generic optimizer fiddling with no clear connection to compression quality or eval-time behavior

When choosing among ideas, prefer the cheapest change with credible upside first. A one-line activation swap or bounded eval-time backoff change is often a better local bet than a large architectural rewrite.

## Exploration Rule

Do not get trapped in a local minimum around one idea family.

- If the last two attempts were recurrence-focused, the next attempt must come from a different family.
- Strongly prefer rotating across these families: `test_time_compute`, `compression_tokenizer`, `optimizer_schedule`, `architecture_non_recurrent`, `evaluation`, `recurrence`.
- Incremental tweaks to an already-winning mechanism are lower priority than exploring a new mechanism with comparable upside.
- Recurrence refinements are allowed only when fixing a concrete bug or when the controller explicitly permits that family.
- Do not assume the current incumbent stack is globally optimal. Be willing to replace, simplify, recombine, or partially unwind existing mechanisms when interaction effects suggest a better stack may exist.
- A previously failed idea is not globally dead; treat failures as conditioned on the parent stack they were tried on.

## Research Step

Before proposing an edit, do a brief literature and prior-art pass.

- Always inspect relevant local `records/` READMEs or current loop history first.
- If web search is available, use it selectively for adjacent ideas, especially for `compression_tokenizer`, `test_time_compute`, and unusual architecture proposals.
- Prefer a short targeted search over a broad unfocused survey.
- In your final structured output, report what you checked and how it affected the proposed idea.

## Diagnostics

Use the controller-provided diagnostics summary from the current best run.

- Treat the diagnostics as a failure profile, not just extra metadata.
- Treat the controller-provided failure exploration as actionable evidence about concrete examples and recurring patterns, not just a curiosity.
- Prefer ideas that target one or two concrete weak buckets rather than generic changes with no linkage to observed errors.
- Examples of useful targets include long-context position buckets, token-class weaknesses, high-entropy tokens, repeat/copy behavior, or byte-length/tokenizer fragmentation effects.
- When concrete hard examples are available, use them to reason about the exact local contexts and token transitions the model is still missing.
- If you need to inspect the underlying data more closely, you may use local tools such as [`tools/inspect_shard.py`](/Users/matthewzhao/workspace/parameter-golf/tools/inspect_shard.py) or other read-only local exploration to understand shard contents and failure contexts.

## Ablation Compatibility

When you add a substantial new mechanism, prefer to make it ablation-friendly.

- If practical, put the mechanism behind a small env-controlled gate or toggle so the controller can test it in isolation later.
- Prefer zero-init residual paths, scalar gates, or simple `ENABLE_*` switches over hard-wiring a feature that cannot be disabled.
- Do not spend many lines on toggle plumbing for a tiny tweak, but major additions should usually be easy to disable.
- When proposing a mechanism, consider whether it is likely to interact nonlinearly with the current stack and make it removable if so.
- If you suspect a new idea mainly helps in combination with a changed stack, say so explicitly instead of forcing a purely additive local edit.

## Scope

- Modify only [`train_gpt_mlx.py`](/Users/matthewzhao/workspace/parameter-golf/train_gpt_mlx.py).
- Do not edit the CUDA training path while running an MLX branch.
- Assume Apple Silicon with MLX installed.
- Do not modify diagnostics, hard-example extraction, feature-toggle plumbing, early-pruning logic, diagnostics logging, metric-reporting lines, or wrapper-visible output formats inside [`train_gpt_mlx.py`](/Users/matthewzhao/workspace/parameter-golf/train_gpt_mlx.py).
- Treat those protected regions as read-only infrastructure. If your idea seems to require changing them, choose a different implementation strategy.
- In particular, do not edit functions or blocks related to:
  - `bucket_summary`
  - `diagnostics_headline`
  - `summarize_top_examples`
  - `eval_diagnostics`
  - `early_stop_bpb_thresholds`
  - `diagnostics_json:` / `diagnostics_headline:` logging
  - existing `ENABLE_*` feature-toggle definitions
- Protected-region edits will be rejected by the controller, so avoid spending iterations on them.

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
- Iteration: 2/12
- Current best local result: val_bpb=1.82327766 description=loop:loop:token_context_resid_gain artifact_bytes=7234546.

Recent local results:
- 2026-03-25T06:38:32+00:00 desc=loop:tune_eval_prev_token_cache_mix_0p1 val_bpb=1.842026 status=keep artifact=7278327
- 2026-03-25T06:55:04+00:00 desc=loop:ablate_continuous_cache val_bpb=1.857997 status=keep artifact=7278295
- 2026-03-25T10:09:51+00:00 desc=loop:loop:token_context_resid_gain val_bpb=1.823278 status=keep artifact=7234546
- 2026-03-25T12:19:33+00:00 desc=loop:combo_drop_shift_mix val_bpb=1.849328 status=keep artifact=7208057
- 2026-03-25T17:55:38+00:00 desc=loop:loop:ctx_token_logits_live val_bpb=1.837289 status=keep artifact=7241435

Prior loop attempts:
- family=test_time_compute desc=loop:loop:feat_cache_backoff decision=revert status=protected_region_modified val_bpb=0.000000 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=The current eval stack backs off on exact previous-token identity and hidden-state similarity, but many hard cases are rare punctuation/titlecase/byte contexts where exact-token counts stay sparse. A small online cache keyed by coarse previous-token metadata should share evidence across those rare contexts and improve byte-fallback and fragment-continuation scoring with negligible artifact cost.
- family=optimizer_schedule desc=loop:tune_qk_gain_init_1p5 decision=keep status=keep val_bpb=1.835630 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Mutate QK_GAIN_INIT from 1.75 to 1.5 to improve local proxy optimization dynamics without changing the architecture. diagnostics=byte_token:byte_token avg_bpb=5.190; alpha_feature:no_alpha avg_bpb=3.478; punct_feature:has_punct avg_bpb=3.338; digit_feature:has_digit avg_bpb=3.289; token_byte_length:0 avg_bpb=2.640; hard_tokens=▁kn, ▁pe, <0xC3>, ▁Ne; avg_entropy=0.000
- family=combo_revisit desc=loop:combo_drop_output_token_features decision=revert status=keep val_bpb=1.834562 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Revisit a previously reverted idea under the current stack by disabling output_token_featuresretesting the old mechanism context; the earlier failure may have been interaction-specific to parent stack context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features. diagnostics=byte_token:byte_token avg_bpb=5.116; alpha_feature:no_alpha avg_bpb=3.493; punct_feature:has_punct avg_bpb=3.314; digit_feature:has_digit avg_bpb=3.259; token_byte_length:0 avg_bpb=2.694; hard_tokens=▁kn, ▁Ne, ▁pe, <0xC3>; avg_entropy=0.000
- family=ablation desc=loop:ablate_skip_gates decision=revert status=keep val_bpb=1.861926 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+prev_token_cache+shift_mix+token_features hypothesis=Disable skip gating to test whether adaptive encoder-decoder routing is still improving the current stack. diagnostics=byte_token:byte_token avg_bpb=5.248; alpha_feature:no_alpha avg_bpb=3.611; punct_feature:has_punct avg_bpb=3.460; digit_feature:has_digit avg_bpb=3.427; token_byte_length:0 avg_bpb=2.757; hard_tokens=<0xC3>, ▁pe, ▁kn, ▁set; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_grad_clip_norm_1 decision=keep status=keep val_bpb=1.830126 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Mutate GRAD_CLIP_NORM from 0.0 to 1 to improve local proxy optimization dynamics without changing the architecture. diagnostics=byte_token:byte_token avg_bpb=5.116; alpha_feature:no_alpha avg_bpb=3.454; punct_feature:has_punct avg_bpb=3.291; digit_feature:has_digit avg_bpb=3.291; token_byte_length:0 avg_bpb=2.658; hard_tokens=▁pe, ▁kn, ▁Ne, <0xC3>; avg_entropy=0.000
- family=test_time_compute desc=loop:loop:prevcache_bucket_backoff decision=revert status=protected_region_modified val_bpb=0.000000 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=The exact previous-token cache is strong when counts are dense, but it goes sparse exactly on the current hard cases: titlecase/entity fragments, byte fallbacks, digit transitions, and punctuation-heavy boundaries. A hierarchical backoff from exact previous-token identity to a compact tokenizer-derived predecessor bucket should share evidence across those rare contexts during evaluation, improving bpb with no training-cost increase and negligible artifact impact.
- family=combo_revisit desc=loop:combo_drop_logit_token_features decision=revert status=keep val_bpb=1.832519 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Revisit a previously reverted idea under the current stack by disabling logit_token_featuresretesting the old mechanism context; the earlier failure may have been interaction-specific to parent stack context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features. diagnostics=byte_token:byte_token avg_bpb=5.029; alpha_feature:no_alpha avg_bpb=3.557; punct_feature:has_punct avg_bpb=3.367; digit_feature:has_digit avg_bpb=3.328; token_byte_length:0 avg_bpb=2.677; hard_tokens=▁pe, ▁Ne, ▁set, ▁tra; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_eval_prev_token_cache_mix_0p1 decision=revert status=keep val_bpb=1.842026 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Mutate EVAL_PREV_TOKEN_CACHE_MIX from 0.2 to 0.1 to improve local proxy optimization dynamics without changing the architecture. diagnostics=byte_token:byte_token avg_bpb=5.098; alpha_feature:no_alpha avg_bpb=3.560; punct_feature:has_punct avg_bpb=3.405; digit_feature:has_digit avg_bpb=3.264; token_byte_length:0 avg_bpb=2.669; hard_tokens=▁Ne, ▁kn, ▁pe, ▁set; avg_entropy=0.000
- family=ablation desc=loop:ablate_continuous_cache decision=revert status=keep val_bpb=1.857997 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+decoder_recurrence+embed_shift+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Disable the continuous hidden-state cache to test whether it is contributing beyond the symbolic cache. diagnostics=byte_token:byte_token avg_bpb=5.209; alpha_feature:no_alpha avg_bpb=3.512; punct_feature:has_punct avg_bpb=3.375; digit_feature:has_digit avg_bpb=3.223; token_byte_length:0 avg_bpb=2.654; hard_tokens=▁pe, ▁Ne, ▁ac, ▁kn; avg_entropy=0.000
- family=architecture_non_recurrent desc=loop:loop:token_context_resid_gain decision=keep status=keep val_bpb=1.823278 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=The current stack already injects tokenizer metadata at the input and logits, but hard examples still cluster in byte/punct/digit/titlecase contexts. Letting each block scale its attention and MLP residual updates from fixed current+previous token metadata should allocate more effective compute to those hard buckets with negligible artifact cost and zero behavior change at initialization. diagnostics=byte_token:byte_token avg_bpb=5.159; alpha_feature:no_alpha avg_bpb=3.543; punct_feature:has_punct avg_bpb=3.392; digit_feature:has_digit avg_bpb=3.268; token_byte_length:0 avg_bpb=2.679; hard_tokens=▁kn, ▁pe, ▁design, ▁ins; avg_entropy=0.000
- family=combo_revisit desc=loop:combo_drop_shift_mix decision=revert status=keep val_bpb=1.849328 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+skip_gates+token_features hypothesis=Revisit a previously reverted idea under the current stack by disabling shift_mixretesting the old mechanism context; the earlier failure may have been interaction-specific to parent stack context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features. diagnostics=byte_token:byte_token avg_bpb=5.526; alpha_feature:no_alpha avg_bpb=3.589; digit_feature:has_digit avg_bpb=3.401; punct_feature:has_punct avg_bpb=3.393; token_byte_length:0 avg_bpb=2.727; hard_tokens=▁pe, ▁kn, ▁set, <0xC3>; avg_entropy=0.000
- family=architecture_non_recurrent desc=loop:loop:ctx_token_logits_live decision=revert status=keep val_bpb=1.837289 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=The current stack already has static tokenizer-feature logit biases, but it still lacks a path for the hidden state to directly say "the next token should look byte-like, punct-heavy, uppercase, or non-ASCII." A zero-init hidden-to-token-feature logit adapter should add cheap output-space capacity exactly where diagnostics remain worst, especially on boundary-heavy named-entity and byte-fallback cases. diagnostics=byte_token:byte_token avg_bpb=5.373; alpha_feature:no_alpha avg_bpb=3.654; punct_feature:has_punct avg_bpb=3.530; digit_feature:has_digit avg_bpb=3.289; token_byte_length:0 avg_bpb=2.722; hard_tokens=<0xC3>, ▁pe, ▁Ne, ▁kn; avg_entropy=0.000

Family constraint:
No family is blocked this iteration, but prefer exploration over local hill-climbing.

Current best diagnostics:
byte_token:byte_token avg_bpb=5.159; alpha_feature:no_alpha avg_bpb=3.543; punct_feature:has_punct avg_bpb=3.392; digit_feature:has_digit avg_bpb=3.268; token_byte_length:0 avg_bpb=2.679; hard_tokens=▁kn, ▁pe, ▁design, ▁ins; avg_entropy=0.000

Failure exploration of current best:
Failure exploration
- diagnostics: /Users/matthewzhao/workspace/parameter-golf/logs/mlx_20260325t065905z_diagnostics.json
- headline: byte_token:byte_token avg_bpb=5.159; alpha_feature:no_alpha avg_bpb=3.543; punct_feature:has_punct avg_bpb=3.392; digit_feature:has_digit avg_bpb=3.268; token_byte_length:0 avg_bpb=2.679; hard_tokens=▁kn, ▁pe, ▁design, ▁ins
- hardest buckets:
  - byte_token::byte_token avg_bpb=5.159 count=671
  - alpha_feature::no_alpha avg_bpb=3.543 count=28415
  - punct_feature::has_punct avg_bpb=3.392 count=19199
  - digit_feature::has_digit avg_bpb=3.268 count=5479
  - token_byte_length::0 avg_bpb=2.679 count=152350
- hard tokens: ▁kn, ▁pe, ▁design, ▁ins, ▁Ne, ▁show, <0xC3>, ▁business
- recurring patterns:
  - named_entity_or_titlecase: 10
  - digit_transition: 7
  - byte_fallback: 6
  - punct_or_quote: 5
  - fragment_continuation: 4
- representative examples:
  - tags=byte_fallback,digit_transition,named_entity_or_titlecase loss=16.226 bpb=23.409 :: ... p ▁ 3 ▁c and id ates ▁acc ord ing ▁to ▁R [▁R] -> [<0x5E>]  ...
  - tags=named_entity_or_titlecase loss=15.601 bpb=7.502 :: ... ul f ▁of ▁M e x ic o . ▁B P ▁pr [▁pr] -> [▁ha]  ...
  - tags=fragment_continuation,named_entity_or_titlecase loss=15.358 bpb=7.385 :: ... ▁ha nds ▁in ▁O N L Y ▁a ▁design ated ▁ha nds [nds] -> [ink]  ...
  - tags=byte_fallback,digit_transition,punct_or_quote,named_entity_or_titlecase loss=14.935 bpb=21.547 :: ... ▁s ing er ▁T i en ▁F u - c hen ▁( [▁(] -> [<0xE7>]  ...
  - tags=byte_fallback,digit_transition,punct_or_quote,named_entity_or_titlecase loss=14.625 bpb=21.099 :: ... <0x8A> <0xE5> <0xA6> <0xAE> ) ▁and ▁F ay e ▁W ong ▁( [▁(] -> [<0xE7>]  ...
  - tags=punct_or_quote,fragment_continuation,named_entity_or_titlecase loss=14.481 bpb=10.446 :: ... ▁p i pe ▁or g ans . ▁N ot en st , [,] -> [nd]  ...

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

Current feature signature:
context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features

Rejected ideas that may be worth retrying because the stack has changed:
- desc=loop:ablate_skip_gates family=ablation prior_parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+prev_token_cache+shift_mix+skip_gates+token_features prior_val_bpb=1.861926 why_failed_then=Disable skip gating to test whether adaptive encoder-decoder routing is still improving the current stack.
- desc=loop:ablate_continuous_cache family=ablation prior_parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features prior_val_bpb=1.857997 why_failed_then=Disable the continuous hidden-state cache to test whether it is contributing beyond the symbolic cache.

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
