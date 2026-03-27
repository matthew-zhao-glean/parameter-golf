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

The current local search has already found many small architectural wins. The incumbent is in the `1.82-1.83` local-MLX band. Prefer high-leverage structural ideas over more tiny local refinements.

### High-priority ideas to try

These are concrete, underexplored directions with strong evidence from literature or the leaderboard. Implement them behind env-controlled toggles where practical.

**Stochastic Weight Averaging (SWA) / EMA for quantization smoothing:**
Maintain an exponential moving average of model weights during the warmdown phase. Use the averaged weights for the final int8 quantization step. This directly targets the ~0.04 bpb gap between pre-quantization (~1.78) and post-quantization (~1.82) scores. The SOTA stack already uses SWA to smooth quantized models. Implementation: accumulate `ema_weight = decay * ema_weight + (1 - decay) * weight` each step during warmdown, then swap in EMA weights before serialization. Gate with `ENABLE_SWA` and `SWA_DECAY` (default ~0.999).

**Gated Linear Units (GLU) in MLP:**
Replace the current `LeakyReLU(0.5)² + single up-proj` MLP with a GLU variant (SwiGLU or ReGLU). Split the hidden dim: use half for the gate and half for the value path, keeping total parameter count equal. GLU variants consistently outperform squared activations in small transformers (PaLM, LLaMA). Gate with `MLP_ACT=reglu` or `MLP_ACT=swiglu` alongside the existing activation selector.

**Weight decay for compression quality:**
Add moderate weight decay (e.g., 0.01-0.1) to matrix parameters. This shrinks weight magnitudes and improves int8 quantization fidelity. The SOTA stack explicitly uses weight decay partly to improve quantization behavior. Gate with `WEIGHT_DECAY` env var (default 0.0 to preserve current baseline).

**Quantization-aware training (QAT) with straight-through estimator:**
During the forward pass, simulate int8 quantization on weights (round to nearest int8 grid, use straight-through for gradients). This teaches the model to be robust to quantization, closing the pre/post-quantization gap. Only activate during the last fraction of training (e.g., last 30% of steps). Gate with `ENABLE_QAT` and `QAT_START_FRAC` (default 0.7).

**RoPE base frequency tuning:**
The current default is `rope_base=10000`. For a 1024 seq_len model, a lower base (1000-5000) could improve short-range positional sensitivity. This is a trivial one-line change via the existing `ROPE_BASE` env var that the loop has never explored. Try values like 1000, 2500, 5000.

**Multi-token prediction auxiliary loss:**
Add a lightweight auxiliary head that predicts 2-3 tokens ahead, sharing the main transformer backbone. This improves representation quality with minimal parameter overhead. Zero-init the aux head and weight the aux loss lightly (0.1-0.2x main loss). Gate with `ENABLE_MULTI_TOKEN_PRED` and `MULTI_TOKEN_LOSS_WEIGHT`.

**Shared QKV projection:**
Instead of separate Q, K, V linear projections, use a single fused projection and slice out Q/K/V from the output. This saves parameters that can be redirected to more layers or wider MLP. Especially effective with GQA where K/V are already smaller. Gate with `ENABLE_SHARED_QKV`.

**Document-aware batching / attention masking:**
The current data loader streams a flat token sequence with no document boundary awareness. If document boundaries are available in the shards, mask cross-document attention so the model doesn't waste capacity learning cross-document transitions. This is a data loader + attention mask change.

**Larger vocab exploration:**
Currently fixed at 1024 tokens. A larger vocab (2048 or 4096) encodes more information per token position. The embedding table costs parameters, but with tied embeddings + int8 compression, the net cost may be offset by better bits-per-byte. Requires re-downloading data with a different tokenizer variant. Try `--variant sp2048` or `--variant sp4096` if available.

### Medium-priority refinements

- eval-time methods remain productive; recent local gains have been disproportionately driven by cache / evaluation logic
- lightweight score-first test-time adaptation proxies that preserve legality of scoring
- compression-aware changes that may slightly worsen local proxy loss but improve artifact headroom

### De-prioritize

- more tiny recurrence-gate tweaks
- more small skip-routing tweaks
- generic optimizer fiddling with no clear connection to compression quality or eval-time behavior

When choosing among ideas, prefer the cheapest change with credible upside first. A one-line RoPE base change or SWA toggle is often a better local bet than a large architectural rewrite.

## Exploration Rule

Do not get trapped in a local minimum around one idea family.

- If the last two attempts were recurrence-focused, the next attempt must come from a different family.
- Strongly prefer rotating across these families: `test_time_compute`, `compression_tokenizer`, `optimizer_schedule`, `architecture_non_recurrent`, `evaluation`, `recurrence`, `quantization_smoothing`, `mlp_variant`, `positional_encoding`, `auxiliary_loss`.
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
- Current best local result: val_bpb=1.82091280 description=loop:tune_qk_gain_init_1p75 artifact_bytes=7236735.

Recent local results:
- 2026-03-26T23:52:13+00:00 desc=loop:combo_drop_logit_token_features val_bpb=1.823616 status=keep artifact=7276069
- 2026-03-27T00:09:47+00:00 desc=loop:tune_eval_prev_token_cache_mix_0p1 val_bpb=1.835408 status=keep artifact=7236886
- 2026-03-27T00:26:54+00:00 desc=loop:ablate_embed_shift val_bpb=1.831419 status=keep artifact=7198137
- 2026-03-27T00:47:15+00:00 desc=loop:combo_drop_logit_token_features val_bpb=1.824246 status=keep artifact=7252163
- 2026-03-27T02:57:00+00:00 desc=loop:loop:reglu_mlp_default val_bpb=1.822391 status=keep artifact=7789132

Prior loop attempts:
- family=evaluation desc=loop:loop:cache_context_focus decision=revert status=protected_region_modified val_bpb=0.000000 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=The current eval caches use mostly global interpolation strengths, but the hardest remaining errors are concentrated in tokenizer-identifiable contexts like byte fallback, punctuation, digits, continuation fragments, and titlecase/non-ASCII spans. A tokenizer-derived context-focus scale should let the existing symbolic and continuous caches trust retrieval more in exactly those hard buckets, improving validation BPB without adding a new cache mechanism or train-time cost.
- family=optimizer_schedule desc=loop:tune_qk_gain_init_1p75 decision=keep status=keep val_bpb=1.821223 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Mutate QK_GAIN_INIT from 1.5 to 1.75 to improve local proxy optimization dynamics without changing the architecture. diagnostics=byte_token:byte_token avg_bpb=5.207; alpha_feature:no_alpha avg_bpb=3.520; punct_feature:has_punct avg_bpb=3.380; digit_feature:has_digit avg_bpb=3.260; token_byte_length:0 avg_bpb=2.675; hard_tokens=▁kn, ▁pe, <0xC3>, ▁inst; avg_entropy=0.000
- family=combo_revisit desc=loop:combo_drop_output_token_features decision=revert status=keep val_bpb=1.823274 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Revisit a previously reverted idea under the current stack by disabling output_token_featuresretesting the old mechanism context; the earlier failure may have been interaction-specific to parent stack context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features. diagnostics=byte_token:byte_token avg_bpb=5.350; alpha_feature:no_alpha avg_bpb=3.492; punct_feature:has_punct avg_bpb=3.320; digit_feature:has_digit avg_bpb=3.241; token_byte_length:0 avg_bpb=2.688; hard_tokens=<0xC3>, ▁kn, ▁Ne, ▁high; avg_entropy=0.000
- family=ablation desc=loop:ablate_prev_token_cache decision=revert status=keep val_bpb=1.858617 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+shift_mix+skip_gates+token_features hypothesis=Disable the symbolic previous-token cache to measure how much of the current local win depends on this eval-time mechanism. diagnostics=byte_token:byte_token avg_bpb=5.254; alpha_feature:no_alpha avg_bpb=3.483; punct_feature:has_punct avg_bpb=3.301; digit_feature:has_digit avg_bpb=3.272; token_byte_length:0 avg_bpb=2.692; hard_tokens=▁kn, <0xC3>, ▁pe, ▁high; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_grad_clip_norm_0p5 decision=revert status=keep val_bpb=1.822756 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Mutate GRAD_CLIP_NORM from 1.0 to 0.5 to improve local proxy optimization dynamics without changing the architecture. diagnostics=byte_token:byte_token avg_bpb=5.254; alpha_feature:no_alpha avg_bpb=3.585; punct_feature:has_punct avg_bpb=3.420; digit_feature:has_digit avg_bpb=3.303; token_byte_length:0 avg_bpb=2.677; hard_tokens=▁Ne, ▁kn, <0xC3>, ▁inst; avg_entropy=0.000
- family=architecture_non_recurrent desc=loop:loop:ctx_token_feature_logits decision=revert status=pruned val_bpb=2.402095 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=The current hard examples are mostly low-entropy next-token class decisions: punctuation-triggered bytes, digit continuations, and titlecase/non-ASCII fragments. A zero-init hidden-to-token-feature logit path should let the model express those class priors directly at the vocab layer, improving these buckets with very small artifact and runtime cost. diagnostics=byte_token:byte_token avg_bpb=24.995; alpha_feature:no_alpha avg_bpb=5.313; digit_feature:has_digit avg_bpb=4.550; punct_feature:has_punct avg_bpb=4.228; token_byte_length:0 avg_bpb=3.810; hard_tokens=<s>, <0xC3>, <0xC2>, <0xE2>; avg_entropy=0.000 crash_excerpt=stopping_early: wallclock_cap train_time:284923ms step:51/200 | saved_model:logs/mlx_20260326t232820z_mlx_model.npz bytes:67523526 | serialized_model_int8_zlib:6307090 bytes (payload:17477048 raw_pickle:17489819 payload_ratio:3.86x) | val_progress:1/16 | val_progress:16/16 | final_int8_zlib_roundtrip val_loss:4.0564 val_bpb:2.4021 eval_time:15424ms | final_int8_zlib_roundtrip_exact val_loss:4.05639350 val_bpb:2.40209546 | diag_progress:1/16 | diag_progress:8/16 | diag_progress:16/16 | diagnostics_json:logs/mlx_20260326t232820z_diagnostics.json | diagnostics_headline:byte_token:byte_token avg_bpb=24.995; alpha_feature:no_alpha avg_bpb=5.313; digit_feature:has_digit avg_bpb=4.550; punct_feature:has_punct avg_bpb=4.228; token_byte_length:0 avg_bpb=3.810; hard_tokens=<s>, <0xC3>, <0xC2>, <0xE2>
- family=combo_revisit desc=loop:combo_drop_logit_token_features decision=revert status=keep val_bpb=1.823616 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Revisit a previously reverted idea under the current stack by disabling logit_token_featuresretesting the old mechanism context; the earlier failure may have been interaction-specific to parent stack context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features. diagnostics=byte_token:byte_token avg_bpb=5.127; alpha_feature:no_alpha avg_bpb=3.528; punct_feature:has_punct avg_bpb=3.397; digit_feature:has_digit avg_bpb=3.280; token_byte_length:0 avg_bpb=2.660; hard_tokens=▁pe, ▁inst, <0xC3>, ▁kn; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_eval_prev_token_cache_mix_0p1 decision=revert status=keep val_bpb=1.835408 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Mutate EVAL_PREV_TOKEN_CACHE_MIX from 0.2 to 0.1 to improve local proxy optimization dynamics without changing the architecture. diagnostics=byte_token:byte_token avg_bpb=5.157; alpha_feature:no_alpha avg_bpb=3.522; punct_feature:has_punct avg_bpb=3.383; digit_feature:has_digit avg_bpb=3.190; token_byte_length:0 avg_bpb=2.683; hard_tokens=▁kn, ▁Ne, ▁pe, ▁ins; avg_entropy=0.000
- family=ablation desc=loop:ablate_embed_shift decision=revert status=keep val_bpb=1.831419 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Disable previous-embedding lexical shortcuts to test whether they are complementary or redundant with newer token-feature paths. diagnostics=byte_token:byte_token avg_bpb=5.024; alpha_feature:no_alpha avg_bpb=3.608; punct_feature:has_punct avg_bpb=3.499; digit_feature:has_digit avg_bpb=3.286; token_byte_length:0 avg_bpb=2.713; hard_tokens=▁design, ▁kn, ▁Ne, ▁pe; avg_entropy=0.000
- family=evaluation desc=loop:loop:last_byte_cache_backoff decision=revert status=protected_region_modified val_bpb=0.000000 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=The current exact previous-token cache helps repeated local transitions, but it stays sparse on rare titlecase, punctuation, digit, and byte-fallback contexts. A second tiny backoff cache keyed by the previous token's last byte should generalize those transition statistics across rare fragments and improve the dominant boundary-sensitive buckets without changing train-time cost or artifact bytes.
- family=combo_revisit desc=loop:combo_drop_logit_token_features decision=revert status=keep val_bpb=1.824246 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Revisit a previously reverted idea under the current stack by disabling logit_token_featuresretesting the old mechanism context; the earlier failure may have been interaction-specific to parent stack context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features. diagnostics=byte_token:byte_token avg_bpb=4.949; alpha_feature:no_alpha avg_bpb=3.477; digit_feature:has_digit avg_bpb=3.341; punct_feature:has_punct avg_bpb=3.312; token_byte_length:0 avg_bpb=2.671; hard_tokens=▁Ne, ▁pe, ▁kn, ▁design; avg_entropy=0.000
- family=architecture_non_recurrent desc=loop:loop:reglu_mlp_default decision=revert status=keep val_bpb=1.822391 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=The current hard errors are mostly local, low-entropy lexical transitions where multiplicative interactions matter: byte fallback after punctuation, digit continuations, and titlecase fragments. A parameter-matched ReGLU MLP should give the existing tokenizer-feature and routing stack a stronger conditional nonlinearity than `leaky_relu^2`, improving those buckets without materially increasing parameter count or MLP FLOPs. diagnostics=byte_token:byte_token avg_bpb=5.367; alpha_feature:no_alpha avg_bpb=3.549; punct_feature:has_punct avg_bpb=3.381; digit_feature:has_digit avg_bpb=3.292; token_byte_length:0 avg_bpb=2.681; hard_tokens=▁pe, <0xC3>, ▁kn, ▁Ne; avg_entropy=0.000

Family constraint:
No family is blocked this iteration, but prefer exploration over local hill-climbing.

Current best diagnostics:
byte_token:byte_token avg_bpb=5.193; alpha_feature:no_alpha avg_bpb=3.468; punct_feature:has_punct avg_bpb=3.294; digit_feature:has_digit avg_bpb=3.260; token_byte_length:0 avg_bpb=2.674; hard_tokens=▁kn, ▁pe, <0xC3>, ▁Ne; avg_entropy=0.000

Failure exploration of current best:
Failure exploration
- diagnostics: /Users/matthewzhao/workspace/parameter-golf/logs/mlx_20260325t180003z_diagnostics.json
- headline: byte_token:byte_token avg_bpb=5.193; alpha_feature:no_alpha avg_bpb=3.468; punct_feature:has_punct avg_bpb=3.294; digit_feature:has_digit avg_bpb=3.260; token_byte_length:0 avg_bpb=2.674; hard_tokens=▁kn, ▁pe, <0xC3>, ▁Ne
- hardest buckets:
  - byte_token::byte_token avg_bpb=5.193 count=671
  - alpha_feature::no_alpha avg_bpb=3.468 count=28415
  - punct_feature::has_punct avg_bpb=3.294 count=19199
  - digit_feature::has_digit avg_bpb=3.260 count=5479
  - token_byte_length::0 avg_bpb=2.674 count=152350
- hard tokens: ▁kn, ▁pe, <0xC3>, ▁Ne, ▁car, ▁tra, ▁design, ▁ac
- recurring patterns:
  - named_entity_or_titlecase: 10
  - digit_transition: 8
  - byte_fallback: 7
  - punct_or_quote: 4
  - fragment_continuation: 3
- representative examples:
  - tags=byte_fallback,digit_transition,named_entity_or_titlecase loss=16.408 bpb=23.671 :: ... p ▁ 3 ▁c and id ates ▁acc ord ing ▁to ▁R [▁R] -> [<0x5E>]  ...
  - tags=byte_fallback,digit_transition,punct_or_quote,named_entity_or_titlecase loss=15.246 bpb=21.995 :: ... ion ▁of ▁J ol in ▁T s a i ’ s ▁( [▁(] -> [<0xE8>]  ...
  - tags=byte_fallback,digit_transition,named_entity_or_titlecase loss=15.237 bpb=21.983 :: ... ▁n en en ▁need s ▁m one y . ▁ 8 <0x7E> [<0x7E>] -> [<0x7D>]  ...
  - tags=byte_fallback,digit_transition,punct_or_quote,named_entity_or_titlecase loss=15.186 bpb=21.909 :: ... <0x9D> <0xE6> <0x9E> <0x97> ) ▁D anc ing ▁D iv a ▁( [▁(] -> [<0xE8>]  ...
  - tags=named_entity_or_titlecase loss=15.161 bpb=7.291 :: ... ul f ▁of ▁M e x ic o . ▁B P ▁pr [▁pr] -> [▁ha]  ...
  - tags=byte_fallback,digit_transition,punct_or_quote,named_entity_or_titlecase loss=14.349 bpb=20.701 :: ... ▁s ing er ▁T i en ▁F u - c hen ▁( [▁(] -> [<0xE7>]  ...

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
- desc=loop:ablate_prev_token_cache family=ablation prior_parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+prev_token_cache+shift_mix+skip_gates+token_features prior_val_bpb=1.858617 why_failed_then=Disable the symbolic previous-token cache to measure how much of the current local win depends on this eval-time mechanism.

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
