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

These are concrete, underexplored directions with strong evidence from literature or the leaderboard. They are ordered by expected impact on **total loss** (not per-token severity on rare buckets). Implement them behind env-controlled toggles where practical.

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

### Key references for high-priority ideas

When implementing the ideas above, cite these papers as starting points (and search for more recent follow-ups):

- **SWA:** Izmailov et al., "Averaging Weights Leads to Wider Optima and Better Generalization" (UAI 2018, arXiv:1803.05407). Also: Athiwaratkun et al., "There Are Many Consistent Explanations of Unlabeled Data" (ICLR 2019) for SWA in low-precision settings.
- **GLU:** Shazeer, "GLU Variants Improve Transformer" (arXiv:2002.05202). Adopted in PaLM (Chowdhery et al., 2022) and LLaMA (Touvron et al., 2023).
- **Weight decay + quantization:** Nagel et al., "Data-Free Quantization Through Weight Equalization and Bias Correction" (ICCV 2019). Also see the parameter-golf SOTA stack notes on WD for quantization.
- **QAT:** Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference" (CVPR 2018, arXiv:1712.05877). Esser et al., "Learned Step Size Quantization" (ICLR 2020).
- **RoPE tuning:** Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding" (arXiv:2104.09864). Also: Chen et al., "Extending Context Window of Large Language Models via Positional Interpolation" (arXiv:2306.15595) for frequency-base effects.
- **Multi-token prediction:** Gloeckle et al., "Better & Faster Large Language Models via Multi-token Prediction" (ICML 2024, arXiv:2404.19737).
- **Shared QKV:** Shazeer, "Fast Transformer Decoding: One Write-Head is All You Need" (arXiv:1911.02150) for multi-query attention; extend to shared projections.
- **Document-aware batching:** Krell et al., "Efficient Sequence Packing without Cross-contamination" (arXiv:2107.02027).
- **Vocab size:** Tao et al., "Scaling Laws with Vocabulary" (arXiv:2407.13623) for optimal vocab sizing under parameter constraints.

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

Before proposing an edit, do a literature and prior-art pass. **At least 50% of all iterations must include at least one external citation** (arxiv paper, conference paper, blog post with technical content, or well-known open-source implementation). The only exempt categories are pure `optimizer_schedule` knob mutations and mechanical `ablation` toggles.

For any iteration in the `architecture_non_recurrent`, `evaluation`, `test_time_compute`, `compression_tokenizer`, `recurrence`, `quantization_smoothing`, `mlp_variant`, `positional_encoding`, or `auxiliary_loss` families, research is **mandatory**. You must:

1. Always inspect relevant local `records/` READMEs or current loop history first.
2. Search for at least one relevant paper or technical reference that motivates the proposed change. Use web search to find arxiv papers, ACL Anthology entries, or well-known technical blog posts.
3. Prefer a short targeted search over a broad unfocused survey.
4. In your `research_queries` output, include the specific papers or references found.
5. In your `research_summary`, explicitly name the paper(s) and explain how they informed the proposed idea. Use the format: `Author et al., "Title" (venue/year)` or `arXiv:XXXX.XXXXX`.

Examples of good citations:
- `Grave et al., "Improving Neural Language Models with a Continuous Cache" (ICLR 2017)` — motivated the continuous cache eval mechanism
- `Shazeer, "GLU Variants Improve Transformer" (arXiv:2002.05202)` — motivates ReGLU/SwiGLU MLP replacement
- `Izmailov et al., "Averaging Weights Leads to Wider Optima and Better Generalization" (UAI 2018)` — motivates SWA for quantization smoothing
- `So et al., "Primer: Searching for Efficient Transformers for Language Modeling" (NeurIPS 2021)` — original source for squared ReLU

For `combo_revisit` iterations, research is optional but encouraged: cite the original paper behind the mechanism being revisited if available.

The goal is to ground the search in established results rather than guessing. A well-cited idea that doesn't work is more informative than an uncited idea that doesn't work.

## Diagnostics

Use the controller-provided diagnostics summary from the current best run.

- Treat the diagnostics as a loss budget, not just a failure profile. **Prioritize by total loss contribution (avg_bpb × byte_fraction), not by per-token severity.**
- The current loss budget breakdown (from the best run) is:
  - **Single-byte tokens (token_byte_length=0):** 37% of bytes, 2.67 bpb → **52% of total loss.** This is the dominant bucket by far. These are individual ASCII characters (letters, digits, punctuation). Improvements here move the overall score the most.
  - **2-byte tokens (token_byte_length=1):** 29% of bytes, 1.66 bpb → 25% of total loss.
  - **Leading-space (word-initial) tokens:** 53% of bytes, 2.01 bpb → slightly harder than continuation tokens (1.81 bpb). Better word-boundary prediction helps the bulk of the data.
  - **Novel tokens (not seen in last 32):** 83% of bytes. The caching mechanisms help the 17% that repeat, but most tokens are novel and need raw model quality.
  - **Alphabetic tokens:** 95% of bytes, 1.83 bpb. Nearly all the data. Any broad capacity or optimization improvement here dominates.
- **Rare hard buckets are loud but small.** Byte fallback tokens are 5.19 bpb but only 0.1% of bytes (0.3% of total loss). Digits are 3.26 bpb but 0.9% of bytes (1.5% of total loss). Punctuation is 3.29 bpb but 3.9% of bytes (7% of total loss). Even eliminating all loss on these buckets would improve overall bpb by less than 0.2.
- **Prefer ideas that improve the model broadly** (better optimization, capacity per parameter, quantization quality, longer context) over ideas that target rare buckets (byte fallback features, CJK handling, digit-specific adapters). A 0.01 bpb improvement on single-byte tokens is worth more than a 1.0 bpb improvement on byte fallback tokens.
- Diagnostic hard examples and per-token failures are still useful for **debugging** (e.g., finding bugs, verifying a mechanism works), but should not drive the research agenda. Do not propose architecture changes primarily motivated by improving byte_token, has_digit, or has_punct buckets unless those changes also plausibly help the dominant single-byte and alphabetic buckets.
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
- Iteration: 11/12
- Current best local result: val_bpb=1.81400633 description=loop:loop:swiglu_mlp_default artifact_bytes=7773451.

Recent local results:
- 2026-03-27T21:29:03+00:00 desc=loop:tune_grad_clip_norm_1 val_bpb=1.818507 status=keep artifact=7760505
- 2026-03-27T21:49:00+00:00 desc=loop:loop:swiglu_mlp_default val_bpb=1.814006 status=keep artifact=7773451
- 2026-03-27T22:07:04+00:00 desc=loop:combo_drop_prev_token_cache_retry_output_token_features val_bpb=1.853930 status=keep artifact=7794506
- 2026-03-27T22:30:21+00:00 desc=loop:tune_eval_prev_token_cache_mix_0p1 val_bpb=1.827076 status=keep artifact=7773761
- 2026-03-27T22:49:04+00:00 desc=loop:ablate_embed_shift val_bpb=1.824928 status=keep artifact=7711808

Prior loop attempts:
- family=optimizer_schedule desc=loop:loop:ema_warmdown_swa decision=revert status=protected_region_modified val_bpb=0.000000 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=The current MLX stack likely gives up measurable bpb at final int8 roundtrip because the last raw warmdown checkpoint is sharper and more quantization-fragile than a local average. Maintaining an EMA only while `lr_mul < 1` and swapping those averaged weights in before serialization should reduce post-quantization drift on the dominant broad token buckets with almost no artifact or training-time cost.
- family=combo_revisit desc=loop:combo_drop_logit_token_features decision=revert status=keep val_bpb=1.825092 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Revisit a previously reverted idea under the current stack by disabling logit_token_featuresretesting the old mechanism context; the earlier failure may have been interaction-specific to parent stack context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features. diagnostics=byte_token:byte_token avg_bpb=5.374; alpha_feature:no_alpha avg_bpb=3.514; punct_feature:has_punct avg_bpb=3.337; digit_feature:has_digit avg_bpb=3.325; token_byte_length:0 avg_bpb=2.683; hard_tokens=▁pe, ▁kn, ▁Ne, <0xC3>; avg_entropy=0.000
- family=optimizer_schedule desc=loop:loop:ema_warmdown_export_swa decision=revert status=protected_region_modified val_bpb=0.000000 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=The current MLX stack likely still loses measurable quality at final int8 roundtrip because the last warmdown checkpoint is sharper and more quantization-fragile than a local average over the same phase. Maintaining a warmdown-only EMA and swapping that averaged state in only for export should reduce post-quantization drift on the dominant broad token buckets with minimal runtime and no artifact-size cost.
- family=architecture_non_recurrent desc=loop:loop:layerwise_rope_base_schedule decision=revert status=keep val_bpb=1.821566 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=A layerwise RoPE base sweep should give early blocks stronger short-range positional sensitivity and late blocks broader context coverage without adding parameters. That should help broad fragment-continuation and boundary-prediction failures on dominant single-byte/alphabetic tokens better than another global base retune. diagnostics=byte_token:byte_token avg_bpb=5.357; alpha_feature:no_alpha avg_bpb=3.510; punct_feature:has_punct avg_bpb=3.347; digit_feature:has_digit avg_bpb=3.328; token_byte_length:0 avg_bpb=2.683; hard_tokens=▁pe, ▁kn, <0xC3>, ▁design; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_qk_gain_init_1p5 decision=keep status=keep val_bpb=1.820332 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Mutate QK_GAIN_INIT from 1.75 to 1.5 to improve local proxy optimization dynamics without changing the architecture. diagnostics=byte_token:byte_token avg_bpb=5.388; alpha_feature:no_alpha avg_bpb=3.523; punct_feature:has_punct avg_bpb=3.357; digit_feature:has_digit avg_bpb=3.276; token_byte_length:0 avg_bpb=2.682; hard_tokens=▁pe, ▁kn, ▁car, ▁design; avg_entropy=0.000
- family=combo_revisit desc=loop:combo_drop_output_token_features decision=keep status=keep val_bpb=1.818003 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Revisit a previously reverted idea under the current stack by disabling output_token_featuresretesting the old mechanism context; the earlier failure may have been interaction-specific to parent stack context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features. diagnostics=byte_token:byte_token avg_bpb=5.255; alpha_feature:no_alpha avg_bpb=3.571; punct_feature:has_punct avg_bpb=3.436; digit_feature:has_digit avg_bpb=3.289; token_byte_length:0 avg_bpb=2.699; hard_tokens=▁kn, <0xC3>, ▁pe, ▁ins; avg_entropy=0.000
- family=ablation desc=loop:ablate_prev_token_cache decision=revert status=keep val_bpb=1.855216 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+shift_mix+skip_gates+token_features hypothesis=Disable the symbolic previous-token cache to measure how much of the current local win depends on this eval-time mechanism. diagnostics=byte_token:byte_token avg_bpb=5.284; alpha_feature:no_alpha avg_bpb=3.511; punct_feature:has_punct avg_bpb=3.348; digit_feature:has_digit avg_bpb=3.289; token_byte_length:0 avg_bpb=2.687; hard_tokens=▁kn, ▁pe, <0xC3>, ▁design; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_grad_clip_norm_1 decision=keep status=keep val_bpb=1.818507 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Mutate GRAD_CLIP_NORM from 0.5 to 1 to improve local proxy optimization dynamics without changing the architecture. diagnostics=byte_token:byte_token avg_bpb=5.267; alpha_feature:no_alpha avg_bpb=3.503; punct_feature:has_punct avg_bpb=3.350; digit_feature:has_digit avg_bpb=3.282; token_byte_length:0 avg_bpb=2.690; hard_tokens=<0xC3>, ▁pe, ▁kn, ▁Ne; avg_entropy=0.000
- family=architecture_non_recurrent desc=loop:loop:swiglu_mlp_default decision=keep status=keep val_bpb=1.814006 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=The current stack already benefits from parameter-matched GLUs, but ReGLU may be leaving quality on the table relative to SwiGLU's smoother gate. Switching the default to `swiglu` should improve broad lexical modeling on the dominant single-byte and alphabetic buckets without changing parameter count or artifact size. diagnostics=byte_token:byte_token avg_bpb=5.378; alpha_feature:no_alpha avg_bpb=3.486; digit_feature:has_digit avg_bpb=3.317; punct_feature:has_punct avg_bpb=3.298; token_byte_length:0 avg_bpb=2.681; hard_tokens=▁pe, ▁kn, ▁Ne, <0xC3>; avg_entropy=0.000
- family=combo_revisit desc=loop:combo_drop_prev_token_cache_retry_output_token_features decision=revert status=keep val_bpb=1.853930 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+shift_mix+skip_gates+token_features hypothesis=Revisit a previously reverted idea under the current stack by disabling prev_token_cache and re-enabling output_token_features; the earlier failure may have been interaction-specific to parent stack context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features. diagnostics=byte_token:byte_token avg_bpb=5.467; alpha_feature:no_alpha avg_bpb=3.552; punct_feature:has_punct avg_bpb=3.381; digit_feature:has_digit avg_bpb=3.349; token_byte_length:0 avg_bpb=2.676; hard_tokens=<0xC3>, ▁pe, ▁kn, ▁Ne; avg_entropy=0.000
- family=optimizer_schedule desc=loop:tune_eval_prev_token_cache_mix_0p1 decision=revert status=keep val_bpb=1.827076 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Mutate EVAL_PREV_TOKEN_CACHE_MIX from 0.2 to 0.1 to improve local proxy optimization dynamics without changing the architecture. diagnostics=byte_token:byte_token avg_bpb=5.300; alpha_feature:no_alpha avg_bpb=3.500; punct_feature:has_punct avg_bpb=3.335; digit_feature:has_digit avg_bpb=3.276; token_byte_length:0 avg_bpb=2.679; hard_tokens=▁kn, ▁pe, ▁Ne, <0xC3>; avg_entropy=0.000
- family=ablation desc=loop:ablate_embed_shift decision=revert status=keep val_bpb=1.824928 parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+prev_token_cache+shift_mix+skip_gates+token_features child=context_token_logits+continuous_cache+decoder_recurrence+logit_token_features+prev_token_cache+shift_mix+skip_gates+token_features hypothesis=Disable previous-embedding lexical shortcuts to test whether they are complementary or redundant with newer token-feature paths. diagnostics=byte_token:byte_token avg_bpb=5.230; alpha_feature:no_alpha avg_bpb=3.555; punct_feature:has_punct avg_bpb=3.431; digit_feature:has_digit avg_bpb=3.245; token_byte_length:0 avg_bpb=2.702; hard_tokens=<0xC3>, ▁pe, ▁kn, ▁Ne; avg_entropy=0.000

Family constraint:
No family is blocked this iteration, but prefer exploration over local hill-climbing.

Current best diagnostics:
byte_token:byte_token avg_bpb=5.378; alpha_feature:no_alpha avg_bpb=3.486; digit_feature:has_digit avg_bpb=3.317; punct_feature:has_punct avg_bpb=3.298; token_byte_length:0 avg_bpb=2.681; hard_tokens=▁pe, ▁kn, ▁Ne, <0xC3>; avg_entropy=0.000

Failure exploration of current best:
Failure exploration
- diagnostics: /Users/matthewzhao/workspace/parameter-golf/logs/mlx_20260327t213120z_diagnostics.json
- headline: byte_token:byte_token avg_bpb=5.378; alpha_feature:no_alpha avg_bpb=3.486; digit_feature:has_digit avg_bpb=3.317; punct_feature:has_punct avg_bpb=3.298; token_byte_length:0 avg_bpb=2.681; hard_tokens=▁pe, ▁kn, ▁Ne, <0xC3>
- hardest buckets:
  - byte_token::byte_token avg_bpb=5.378 count=671
  - alpha_feature::no_alpha avg_bpb=3.486 count=28415
  - digit_feature::has_digit avg_bpb=3.317 count=5479
  - punct_feature::has_punct avg_bpb=3.298 count=19199
  - token_byte_length::0 avg_bpb=2.681 count=152350
- hard tokens: ▁pe, ▁kn, ▁Ne, <0xC3>, ▁set, ▁design, ▁read, ▁inst
- recurring patterns:
  - named_entity_or_titlecase: 8
  - fragment_continuation: 6
  - digit_transition: 2
  - byte_fallback: 1
  - punct_or_quote: 1
- representative examples:
  - tags=named_entity_or_titlecase loss=18.613 bpb=8.951 :: ... ul f ▁of ▁M e x ic o . ▁B P ▁pr [▁pr] -> [▁ha]  ...
  - tags=byte_fallback,digit_transition,named_entity_or_titlecase loss=15.887 bpb=22.919 :: ... ▁n en en ▁need s ▁m one y . ▁ 8 <0x7E> [<0x7E>] -> [<0x7D>]  ...
  - tags=punct_or_quote,named_entity_or_titlecase loss=15.667 bpb=7.534 :: ... ▁should er ▁to ▁a ▁cl ub ▁where ▁T r in ity ▁int [▁int] -> [...]  ...
  - tags=named_entity_or_titlecase loss=15.174 bpb=7.297 :: ... ▁Ch air ▁and ▁some ▁c r un c hes ▁with ▁ab s [s] -> [▁fe]  ...
  - tags=fragment_continuation,named_entity_or_titlecase loss=14.705 bpb=5.304 :: ... ra nd p are nt s ▁w is hes . ▁S te [te] -> [alth]  ...
  - tags=fragment_continuation,named_entity_or_titlecase loss=14.676 bpb=10.586 :: ... ▁p ast ? ▁S he ' s ▁m ell ll ll ll [ll] -> [ll]  ...

Current active feature stack:
- decoder_recurrence: on (1) :: Shared decoder-tail recurrence
- shift_mix: on (1) :: Causal hidden-state shift mixing
- embed_shift: on (1) :: Previous-embedding lexical shortcut
- skip_gates: on (1) :: Token-conditioned encoder/decoder skip routing
- token_features: on (1) :: Input-side tokenizer metadata features
- output_token_features: off (0) :: Output-side token metadata projection
- logit_token_features: on (1) :: Metadata-conditioned logit biases
- context_token_logits: on (1) :: Context-conditioned token logit adapter
- prev_token_cache: on (1) :: Eval-time symbolic previous-token cache
- continuous_cache: on (1) :: Eval-time continuous hidden-state cache

Current feature signature:
context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+prev_token_cache+shift_mix+skip_gates+token_features

Rejected ideas that may be worth retrying because the stack has changed:
- desc=loop:combo_drop_logit_token_features family=combo_revisit prior_parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features prior_val_bpb=1.825092 why_failed_then=Revisit a previously reverted idea under the current stack by disabling logit_token_featuresretesting the old mechanism context; the earlier failure may have been interaction-specific to parent stack context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features.
- desc=loop:combo_drop_prev_token_cache_retry_output_token_features family=combo_revisit prior_parent=context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+prev_token_cache+shift_mix+skip_gates+token_features prior_val_bpb=1.853930 why_failed_then=Revisit a previously reverted idea under the current stack by disabling prev_token_cache and re-enabling output_token_features; the earlier failure may have been interaction-specific to parent stack context_token_logits+continuous_cache+decoder_recurrence+embed_shift+logit_token_features+output_token_features+prev_token_cache+shift_mix+skip_gates+token_features.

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
