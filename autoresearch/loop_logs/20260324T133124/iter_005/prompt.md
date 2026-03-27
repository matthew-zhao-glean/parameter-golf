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
- Iteration: 5/8
- Current best local result: val_bpb=1.84533927 description=loop:tune_qk_gain_init_1p75 artifact_bytes=7304452.

Recent local results:
- 2026-03-24T19:17:44+00:00 desc=loop:loop:prevcache_edge_backoff val_bpb=1.852762 status=keep artifact=7303408
- 2026-03-24T19:34:17+00:00 desc=loop:ablate_skip_gates val_bpb=1.875802 status=keep artifact=7347244
- 2026-03-24T20:51:09+00:00 desc=loop:loop:cont_cache_topk16 val_bpb=1.838361 status=keep artifact=7300366
- 2026-03-24T21:10:46+00:00 desc=loop:tune_qk_gain_init_1p75 val_bpb=1.845339 status=keep artifact=7304452
- 2026-03-24T21:28:27+00:00 desc=loop:ablate_shift_mix val_bpb=1.867812 status=keep artifact=7287666

Prior loop attempts:
- family=test_time_compute desc=loop:loop:cont_cache_prev_edge decision=revert status=keep val_bpb=1.845684 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=The continuous hidden-state cache is currently similarity-only, so it can retrieve semantically related neighbors with the wrong boundary morphology. Upweighting neighbors whose predecessor tokens share leading-space, boundary, and last-byte traits should make cache interpolation more selective for quote/punctuation/fragment transitions, improving the dominant `boundary_context` bucket with no training-cost or artifact-size increase. diagnostics=byte_token:byte_token avg_bpb=5.204; alpha_feature:no_alpha avg_bpb=3.510; punct_feature:has_punct avg_bpb=3.348; digit_feature:has_digit avg_bpb=3.272; token_byte_length:0 avg_bpb=2.685; hard_tokens=▁pe, ▁Ne, ▁kn, <0xC3>; avg_entropy=0.000
- family=architecture_non_recurrent desc=loop:loop:ctx_token_logits_fix decision=revert status=protected_region_modified val_bpb=0.000000 parent=? child=? hypothesis=The model already has static tokenizer-feature logit biases, but it still cannot let the hidden state directly decide when the next token should come from coarse classes like boundary, continuation, byte, or punctuation-heavy pieces. A zero-init hidden-to-token-feature logit adapter should improve the dominant boundary-context errors with very small artifact cost while preserving baseline behavior at initialization.
- family=optimizer_schedule desc=loop:tune_qk_gain_init_1p75 decision=revert status=keep val_bpb=1.847681 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Mutate QK_GAIN_INIT from 1.5 to 1.75 to improve local proxy optimization dynamics without changing the architecture. diagnostics=byte_token:byte_token avg_bpb=5.221; alpha_feature:no_alpha avg_bpb=3.612; punct_feature:has_punct avg_bpb=3.455; digit_feature:has_digit avg_bpb=3.343; token_byte_length:0 avg_bpb=2.699; hard_tokens=▁kn, <0xC3>, ▁Ne, ▁pe; avg_entropy=0.000
- family=ablation desc=loop:ablate_continuous_cache decision=revert status=keep val_bpb=1.870924 parent=context_token_logits+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Disable the continuous hidden-state cache to test whether it is contributing beyond the symbolic cache. diagnostics=byte_token:byte_token avg_bpb=5.113; alpha_feature:no_alpha avg_bpb=3.526; punct_feature:has_punct avg_bpb=3.355; digit_feature:has_digit avg_bpb=3.297; token_byte_length:0 avg_bpb=2.673; hard_tokens=▁Ne, ▁kn, ▁pe, ▁set; avg_entropy=0.000
- family=architecture_non_recurrent desc=loop:loop:feature_shift_gates decision=revert status=protected_region_modified val_bpb=0.000000 parent=? child=? hypothesis=The current model already has useful causal lexical shortcuts (`shift_mix` and `embed_shift`), but they are applied with the same strength for every token. A tiny zero-init tokenizer-feature gate should let boundary and continuation contexts selectively increase or decrease those shortcuts, improving the dominant `boundary_context` bucket with negligible artifact cost and no eval-time complexity.
- family=optimizer_schedule desc=loop:tune_logit_softcap_24 decision=revert status=keep val_bpb=1.848757 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Mutate LOGIT_SOFTCAP from 30.0 to 24 to improve local proxy optimization dynamics without changing the architecture. diagnostics=byte_token:byte_token avg_bpb=5.328; alpha_feature:no_alpha avg_bpb=3.540; punct_feature:has_punct avg_bpb=3.373; digit_feature:has_digit avg_bpb=3.349; token_byte_length:0 avg_bpb=2.665; hard_tokens=▁kn, ▁Ne, ▁design, ▁tra; avg_entropy=0.000
- family=test_time_compute desc=loop:loop:prevcache_edge_backoff decision=revert status=keep val_bpb=1.852762 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=The exact previous-token cache is too sparse on quote, punctuation, and fragment transitions, which align with the dominant boundary-heavy diagnostics. A tiny morphology-conditioned backoff distribution should preserve exact-cache wins while improving retrieval quality in sparse boundary-like contexts at zero train-time cost. diagnostics=byte_token:byte_token avg_bpb=5.073; alpha_feature:no_alpha avg_bpb=3.521; punct_feature:has_punct avg_bpb=3.347; digit_feature:has_digit avg_bpb=3.247; token_byte_length:0 avg_bpb=2.681; hard_tokens=▁Ne, ▁pe, ▁kn, ▁set; avg_entropy=0.000
- family=ablation desc=loop:ablate_skip_gates decision=revert status=keep val_bpb=1.875802 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+token_features hypothesis=Disable skip gating to test whether adaptive encoder-decoder routing is still improving the current stack. diagnostics=byte_token:byte_token avg_bpb=5.362; alpha_feature:no_alpha avg_bpb=3.596; digit_feature:has_digit avg_bpb=3.447; punct_feature:has_punct avg_bpb=3.420; token_byte_length:0 avg_bpb=2.751; hard_tokens=<0xC3>, ▁kn, ▁design, ▁pe; avg_entropy=0.000
- family=evaluation desc=loop:loop:cont_cache_topk16 decision=revert status=keep val_bpb=1.838361 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=The current continuous cache mixes over every state in its local window, which can let many mediocre neighbors wash out the few retrievals that matter for rare boundary transitions. Restricting the cache to the top-k hidden-state matches should make eval-time interpolation more selective for quote, punctuation, and short-fragment contexts, improving the dominant boundary-context failures without changing train-time cost or artifact size much. diagnostics=byte_token:byte_token avg_bpb=5.090; alpha_feature:no_alpha avg_bpb=3.539; punct_feature:has_punct avg_bpb=3.388; digit_feature:has_digit avg_bpb=3.282; token_byte_length:0 avg_bpb=2.672; hard_tokens=▁pe, ▁Ne, ▁kn, ▁set; avg_entropy=0.000
- family=architecture_non_recurrent desc=loop:loop:ctx_token_logits_live decision=revert status=protected_region_modified val_bpb=0.000000 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=The current stack already has static tokenizer-feature logit biases, but it still cannot let the hidden state directly increase mass on boundary, continuation, punctuation-heavy, or byte-like next-token classes. A zero-init hidden-to-token-feature output adapter should target the boundary-context failures more directly with very small artifact cost while preserving baseline behavior at initialization.
- family=optimizer_schedule desc=loop:tune_qk_gain_init_1p75 decision=keep status=keep val_bpb=1.845339 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Mutate QK_GAIN_INIT from 1.5 to 1.75 to improve local proxy optimization dynamics without changing the architecture. diagnostics=byte_token:byte_token avg_bpb=5.235; alpha_feature:no_alpha avg_bpb=3.568; punct_feature:has_punct avg_bpb=3.410; digit_feature:has_digit avg_bpb=3.288; token_byte_length:0 avg_bpb=2.688; hard_tokens=▁Ne, ▁kn, ▁pe, <0xC3>; avg_entropy=0.000
- family=ablation desc=loop:ablate_shift_mix decision=revert status=keep val_bpb=1.867812 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+skip_gates+token_features hypothesis=Disable causal hidden-state shift mixing to test whether the current stack still benefits from this lexical path. diagnostics=byte_token:byte_token avg_bpb=5.182; alpha_feature:no_alpha avg_bpb=3.594; punct_feature:has_punct avg_bpb=3.429; digit_feature:has_digit avg_bpb=3.342; token_byte_length:0 avg_bpb=2.716; hard_tokens=▁kn, <0xC3>, ▁pe, ▁ac; avg_entropy=0.000

Family constraint:
No family is blocked this iteration, but prefer exploration over local hill-climbing.

Current best diagnostics:
byte_token:byte_token avg_bpb=5.235; alpha_feature:no_alpha avg_bpb=3.568; punct_feature:has_punct avg_bpb=3.410; digit_feature:has_digit avg_bpb=3.288; token_byte_length:0 avg_bpb=2.688; hard_tokens=▁Ne, ▁kn, ▁pe, <0xC3>; avg_entropy=0.000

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
No rejected ideas are currently eligible for retry under the changed stack.

Instructions for this iteration:
1. Inspect the target file, current results, and local prior-art notes before deciding on a change.
2. If search is available, do a short targeted literature search for the chosen idea family before editing.
3. Make exactly one coherent improvement attempt in the target file.
4. Do not run training yourself. The controller will run the experiment after you finish editing.
5. Do not modify files outside the target file.
6. Do not edit the autoresearch scripts or prompt files.
7. Use the diagnostics to target a concrete weakness when possible instead of only optimizing the aggregate score.
8. Keep the change bounded and explain why it is novel relative to existing prior art.
9. Avoid repeating prior failed ideas unless you are explicitly fixing the failure mode or the parent stack has materially changed and you can state why that changes the interaction.
10. Your chosen `idea_family` must respect the family constraint.
11. If you add a substantial new mechanism, prefer to make it ablation-friendly via a small env-controlled toggle or zero-init gate when practical.

Your final response must match the JSON schema. Use a short TSV-safe `description` for this experiment and fill in `research_summary` plus `research_queries`.
