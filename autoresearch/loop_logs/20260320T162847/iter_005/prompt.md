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

## Scope

- Modify only [`train_gpt_mlx.py`](/Users/matthewzhao/workspace/parameter-golf/train_gpt_mlx.py).
- Do not edit the CUDA training path while running an MLX branch.
- Assume Apple Silicon with MLX installed.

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
- Iteration: 5/6
- Current best local result: val_bpb=1.97881493 description=loop:tune_scalar_lr_0p0428 artifact_bytes=7254765.

Recent local results:
- 2026-03-20T23:26:08+00:00 desc=loop:loop:loop:embed_shift_lexical val_bpb=1.980930 status=keep artifact=7256851
- 2026-03-20T23:46:39+00:00 desc=loop:loop:eval_adaptive_recur val_bpb=1.992744 status=keep artifact=7258629
- 2026-03-21T00:07:05+00:00 desc=loop:tune_warmdown_iters_1500 val_bpb=2.029743 status=keep artifact=6936520
- 2026-03-21T07:14:38+00:00 desc=loop:loop:embed_bigram_gate val_bpb=1.985121 status=keep artifact=7312931
- 2026-03-21T07:28:45+00:00 desc=loop:tune_scalar_lr_0p0428 val_bpb=1.978815 status=keep artifact=7254765

Prior loop attempts:
- family=architecture_non_recurrent desc=loop:skip_rms_norm decision=revert status=keep val_bpb=2.186455 hypothesis=Normalize encoder-to-decoder skip activations with RMSNorm before applying the learned skip weights. This should make the U-Net-style skip path more stable across depth and reduce the burden on per-channel skip gates to compensate for activation scale drift, improving parameter efficiency at essentially zero artifact cost.
- family=recurrence desc=loop:loop:last_block_recur1 decision=keep status=keep val_bpb=2.169912 hypothesis=Add one zero-initialized recurrent refinement pass over the final decoder block, gated by a learned vector. This keeps the model exactly at baseline at initialization, adds negligible parameters, and tests whether a small amount of extra shared-depth compute improves local MLX quality without the instability of fully shared-core recurrence.
- family=recurrence desc=loop:loop:train_recur_scale decision=keep status=keep val_bpb=2.168682 hypothesis=The current MLX optimizer split leaves top-level control tensors like `recur_scale` outside every optimizer group, so the zero-init final-block recurrence cannot actually learn. Training that gate should turn the existing extra-depth path from a no-op into a real parameter-efficient recurrence signal with negligible artifact cost.
- family=recurrence desc=loop:loop:token_recur_gate decision=keep status=keep val_bpb=2.168084 hypothesis=The current last-block recurrence uses a fixed learned vector, so every token gets the same amount of extra depth. Reusing that vector as a token-conditioned router should focus recurrence on harder states while keeping parameter cost essentially unchanged, improving quality per artifact byte.
- family=recurrence desc=loop:loop:delta_recur_gate decision=keep status=keep val_bpb=2.167197 hypothesis=The current token-conditioned recurrence gate only looks at the pre-update hidden state, so it may spend extra depth on tokens that are salient but not actually in need of refinement. Adding a second zero-init control vector that gates on the normalized recurrent delta should focus the final shared block on tokens where the proposed update is large and coherent, improving quality per parameter with only one extra dim-sized tensor.
- family=architecture_non_recurrent desc=loop:loop:causal_shift_mix decision=keep status=keep val_bpb=2.034630 hypothesis=Add a zero-initialized per-channel causal token-shift path inside every block so the model can cheaply interpolate each state toward the previous token before attention/MLP. This gives the small SP1024 model an explicit bigram/local-smoothing mechanism at negligible artifact cost while preserving exact baseline behavior at initialization.
- family=optimizer_schedule desc=loop:loop:control_lr_boost decision=keep status=keep val_bpb=1.991249 hypothesis=The zero-init control tensors introduced by recent recurrence and causal-shift changes likely learn too slowly when they share the generic scalar Adam schedule. Giving only those routing and mixing controls their own boosted LR should help them leave the baseline manifold earlier without destabilizing the large matrix updates.
- family=architecture_non_recurrent desc=loop:loop:loop:embed_shift_lexical decision=keep status=keep val_bpb=1.980930 hypothesis=The current causal shift path only mixes each block toward the previous token's current hidden state, which can lose lexical bigram information after several layers. Adding a separate zero-initialized per-channel shortcut from the previous token's original embedding should preserve cheap token-identity context across depth and improve compression at negligible artifact cost.
- family=test_time_compute desc=loop:loop:eval_adaptive_recur decision=revert status=keep val_bpb=1.992744 hypothesis=The learned final-block recurrence gate already identifies token states that still want refinement after the trained forward pass. Reusing that router at evaluation for one extra damped recurrence step only on high-gate tokens should add selective test-time depth without increasing train cost or artifact size, improving val_bpb if the gate is a good hardness signal.
- family=optimizer_schedule desc=loop:tune_warmdown_iters_1500 decision=revert status=keep val_bpb=2.029743 hypothesis=Mutate WARMDOWN_ITERS from 1200 to 1500 to improve local proxy optimization dynamics without changing the architecture.
- family=architecture_non_recurrent desc=loop:loop:embed_bigram_gate decision=revert status=keep val_bpb=1.985121 hypothesis=The current additive previous-token embedding shortcut preserves lexical context, but it cannot represent token-pair interactions directly. Adding a zero-initialized per-channel bigram feature from the elementwise product of the current and previous raw embeddings should give the small model a cheap explicit lexical bigram signal across depth while preserving exact baseline behavior at initialization.
- family=optimizer_schedule desc=loop:tune_scalar_lr_0p0428 decision=keep status=keep val_bpb=1.978815 hypothesis=Mutate SCALAR_LR from 0.04 to 0.0428 to improve local proxy optimization dynamics without changing the architecture.

Family constraint:
No family is blocked this iteration, but prefer exploration over local hill-climbing.

Instructions for this iteration:
1. Inspect the target file and current results.
2. Make exactly one coherent improvement attempt in the target file.
3. Do not run training yourself. The controller will run the experiment after you finish editing.
4. Do not modify files outside the target file.
5. Do not edit the autoresearch scripts or prompt files.
6. Keep the change bounded and explain why it is novel relative to existing prior art.
7. Avoid repeating prior failed ideas unless you are explicitly fixing the failure mode and can state how.
8. Your chosen `idea_family` must respect the family constraint.

Your final response must match the JSON schema. Use a short TSV-safe `description` for this experiment.
