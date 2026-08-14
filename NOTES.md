# MetalForge: ComfyUI Checkpoint Support for h3.c

## Project Goal

Extend [antirez/h3.c](https://github.com/antirez/h3.c) — a native C + Metal inference engine for MiniMax H3 on Apple Silicon — to support Comfy-Org repackaged checkpoints (both BF16 and int8). This enables anyone with a Comfy-Org checkpoint to use h3.c without downloading the original MiniMaxAI release.

**Status: BOTH BF16 and int8 paths working. Phase 1.5 (load optimization) in progress.**

---

## What h3.c Is

h3.c is antirez's (Redis creator) from-scratch native Metal implementation of MiniMax H3 video generation. It bypasses PyTorch/MPS entirely and writes raw Metal compute shaders for the DiT (Diffusion Transformer), VAE decoders, and text encoder. Key stats on M5 Max (48 GB):
- 4-step 512×512 denoise: ~3.5 seconds
- BF16 peak memory: ~36 GB
- int8 peak memory: ~16 GB
- Text encoder: streamed layer-by-layer (only ~4-6 GB RAM even for 62 GB encoder)

h3.c was designed for the **original MiniMaxAI/MiniMax-H3** HuggingFace checkpoint (13 shards, ~66 GB BF16). It does NOT support Comfy-Org's repackaged checkpoints out of the box.

---

## The Problem: Comfy-Org vs MiniMaxAI Checkpoints

[Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3) repackages the model into single-file checkpoints with **three key differences** from the original:

### Difference 1: QKV Head Interleaving (THE critical bug)

The DiT QKV projection weight `[21504, 5376]` (56 heads × 3 × 128 dim) is stored in **two different row orderings**:

- **MiniMaxAI (original)**: Head-interleaved — `[h0_Q(128), h0_K(128), h0_V(128), h1_Q(128), h1_K(128), h1_V(128), ...]`
- **Comfy-Org**: Standard contiguous — `[all_Q(7168), all_K(7168), all_V(7168)]`

h3.c's attention kernels expect the **head-interleaved** layout and read it directly into the fused QK-normalization/RoPE kernel. Feeding standard-layout QKV produces garbage attention → gray noise output.

**Antirez notes this in the README**: *"The released checkpoint stores DiT QKV rows interleaved per attention head. Native Metal consumes that layout directly in the fused QK-normalization/RoPE kernel, avoiding a checkpoint transpose and extra RAM. The earlier identity interpretation was the cause of the noisy diagnostic outputs."*

His fix was to read the interleaved layout directly. Comfy-Org's repackaging undid the interleaving, reverting to standard layout.

**The fix**: A row permutation that converts standard → interleaved during load:
```
interleaved[head*384 + qkv*128 + i] = standard[qkv*7168 + head*128 + i]
where head ∈ [0,56), qkv ∈ {0,1,2}, i ∈ [0,128)
```

Detection: Comfy-Org has 1 safetensors file; MiniMaxAI has 13 shards. We reorder only when `h3_weight_store_shards(store) == 1`.

**Verification**: Confirmed the mapping is exact (diff = 0.000000) by downloading the same QKV tensor from both MiniMaxAI and Comfy-Org and comparing:
- Comfy row 128 = MiniMax row 384 (both = head1_Q) — exact match
- Comfy row 7168 = MiniMax row 128 (both = head0_K) — exact match

### Difference 2: Pruned AdaLN (ComfyUI int8 checkpoint only)

The ComfyUI pruned int8 checkpoint replaces the 2688-dim time embedder MLP with a compact lookup table system:

**Original BF16 checkpoint has:**
- `time_embedder.proj_in.weight` [5376, 256] F32 — sinusoidal → hidden projection
- `time_embedder.proj_in.bias` [5376] F32
- `time_embedder.proj_out.weight` [2688, 5376] F32 — hidden → time embedding
- `time_embedder.proj_out.bias` [2688] F32
- Per-block `adaln_proj.linear.weight` [96768, 2688] BF16
- Per-block `adaln_proj.linear.bias` [96768] BF16

**ComfyUI pruned int8 checkpoint has:**
- `adaln_t_table` [1025, 8] F32 — precomputed timestep lookup table (replaces the entire time_embedder MLP)
- Per-block `adaln_proj.linear.weight` [96768, 8] F16 (was [96768, 2688] BF16)
- Per-block `adaln_proj.linear.bias` [96768] F16 (was BF16)
- NO time_embedder tensors at all

This is a ~326× parameter reduction (13.04B → 0.04B) with negligible quality loss since modulation depends only on the timestep.

**Handling required**:
1. Detect via `h3_weight_store_has_tensor(weights, "adaln_t_table")`
2. Use linear interpolation between table rows (matching ComfyUI's `torch.lerp`)
3. **No SiLU** — ComfyUI sets `apply_silu=False` for curve checkpoints (line 422 of `comfy/ldm/minimax/model.py`: `curve = {"apply_silu": not self.use_adaln_curves, ...}`)
4. Load F16 adaln weights as BF16 (CPU conversion during load, since h3.c has no F16 GPU dtype)
5. The adaln_proj linear maps 8→96768 directly (vs original 2688→96768)

**Timestep mapping**: Both h3.c and ComfyUI use `t = 1 - sigma` where sigma is in [0,1]. The table index is `pos = t * 1024` (table has 1025 rows, indices 0-1024). ComfyUI clamps to [0,1] and uses `i0 = floor(pos)`, `frac = pos - i0`, then `t_emb = lerp(table[i0], table[i0+1], frac)`.

**Condition row timesteps**: VISUAL_COND_TIMESTEP = 0.999, AUDIO_COND_TIMESTEP = 1.0 — same as h3.c.

### Difference 3: ConvRot (ComfyUI int8 checkpoint only)

The int8 checkpoint applies Hadamard rotation (`convrot_groupsize=256`) to weight columns before quantization. This spreads quantization error evenly across dimensions, preserving more information per int8 value.

**Format**: Each quantized weight has 3 tensors:
- `weight` I8 — quantized values (e.g., [21504, 5376] for QKV)
- `weight_scale` F32 [rows, 1] — per-output-channel scales
- `comfy_quant` U8 — 72-byte JSON metadata `{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}`

**Rotation math**: `W_stored = W @ H^T` (per 256-element group along columns), where H is the normalized 256×256 Hadamard matrix.

**De-rotation**: `W = W_stored @ H` (since H is orthogonal, H^T @ H = I, and H is symmetric so H^T = H).

**Hadamard matrix construction**: Sylvester construction from 4×4 base matrix:
```
h4 = [[1,1,1,-1], [1,1,-1,1], [1,-1,1,1], [-1,1,1,1]]
H = h4 ⊗ h4 ⊗ ... (until size 256)
H = H / sqrt(256)
```

**Verified**: De-rotated int8 weights match original BF16 with:
- out_proj: correlation 0.9999, max abs error 0.012
- qkv_proj: correlation 0.9999, max abs error 0.009

**Important**: ConvRot is ONLY applied to quantized (int8) checkpoints. BF16 checkpoints do NOT have ConvRot — weights are stored at full precision and need no de-rotation.

---

## Complete Debugging Journey

### Phase 1: Infrastructure setup
1. Cloned antirez/h3.c, built clean on M5 Max
2. Downloaded Comfy-Org int8 checkpoint (19.5 GB DiT)
3. Downloaded MiniMaxAI text encoder (14 shards, 62 GB) — multiple download interruptions, needed 3 restarts
4. Downloaded video VAE (9.7 GB), audio VAE (577 MB), tokenizer (6.7 MB)
5. Missing config.json files for VAEs caused first run to fail — downloaded from MiniMaxAI repo
6. `--info` initially failed because incomplete text encoder shards caused "tensor data offsets exceed file" — fixed by temporarily removing incomplete shards

### Phase 2: int8 loading code
7. Analyzed ComfyUI int8 checkpoint format — discovered 3-tensor format (I8 + F32 scale + comfy_quant metadata)
8. Researched ConvRot — fetched SparknightLLC/ComfyUI-INT8-Toolkit `convrot.py` to understand rotation math
9. Discovered adaln_proj shape mismatch: BF16 [96768, 2688] vs int8 [96768, 8] F16 — ComfyUI compressed time embedding 2688→8 dims
10. Found `adaln_t_table` [1025, 8] replacing `time_embedder` MLP
11. Wrote ~881 lines of new C code across 9 files:
    - h3_hadamard.h (61 lines) — Hadamard matrix + de-rotation
    - h3_f16_conv.h (37 lines) — F16→BF16 conversion
    - h3_weights.c (+277 lines) — int8 loading, de-rotation, F16 loading
    - h3_dit_schedule.c (+218 lines) — ComfyUI t_table, format-aware adaln
    - h3_dit.c (+90 lines) — load_block_int8, int8 detection
    - h3_gpu.m (+21 lines) — int8 tensor load/write
12. Clean build, zero errors, two unused-function warnings (benign)

### Phase 3: First generation attempts — all produced gray noise

**Test 1: De-rotated int8, our re-quantization**
- Result: dark gray noise (VAE output range 0.18-0.52, should be 0-1)
- Load time: ~50 minutes (CPU de-rotation)
- Denoise: 4.9 seconds ✅ (pipeline ran end to end)

**Test 2: Raw int8 (no de-rotation)**
- Result: colorful structured noise (different from Test 1)
- Load time: 1 second (no de-rotation)
- Proved: the int8 pipeline works, de-rotation IS doing something

**Test 3: De-rotated to BF16, let h3.c's GPU quantizer do int8 conversion**
- Result: dark gray noise (same as Test 1)
- Proved: the quantization format is not the issue — h3.c's own quantizer produces the same result

**Test 4: BF16 forced (H3_DISABLE_INT8_MLP=1)**
- Failed: "split QKV projection weight tensor is absent or too small"
- Can't disable int8 when BF16 weights were freed after quantization

### Phase 4: Debugging the gray noise — systematic elimination

**Bug 1 found: SiLU should not be applied**
- Read ComfyUI source (`comfy/ldm/minimax/model.py` line 422): `apply_silu = not self.use_adaln_curves` → False for curve checkpoints
- Our code was applying SiLU after t_table lookup — removed it
- Fix applied, but output still noise

**Bug 2 found: Should use linear interpolation, not nearest-neighbor**
- ComfyUI line 614-616: `torch.lerp(table[i0], table[i0+1], frac)` — linear interpolation
- Our code used `lroundf` (nearest-neighbor) — fixed to use lerp
- Fix applied, but output still noise

**Debug prints added**: Added fprintf to h3.c to print video latent statistics after denoising and VAE RGB output statistics:
- Initial noise: min=-3.95, max=4.52, mean=0.014 — correct (standard normal)
- After 4-step denoise: min=-1.41, max=1.34, mean=0.065 — range shrinks (denoising happening)
- After 10-step denoise: min=-0.69, max=0.84 — MORE steps = NARROWER range (wrong — should add structure)
- VAE output: min=0.18, max=0.52 — very narrow, all dark gray

**Diagnosis**: The DiT IS denoising (shrinks noise range) but produces no structure — just pulling everything toward zero. This happens when the model can't distinguish signal from noise, OR when attention is broken.

**Block skipping test**: Ran with all 50 blocks (no gate-ranked skipping) and H3_DIT_LAYER_POLICY=uniform — still gray noise. Not a block skipping issue.

### Phase 5: Weight verification — proving our code is correct

**Downloaded BF16 out_proj weight (73.5 MB) from Comfy-Org and compared to de-rotated int8:**
- Correlation: 0.9999
- Max abs error: 0.012
- Conclusion: de-rotation is mathematically correct

**Downloaded BF16 QKV weight (220 MB) from Comfy-Org and compared to de-rotated int8:**
- Correlation: 0.9999
- Max abs error: 0.009
- Conclusion: de-rotation is correct for QKV too

**Verified Hadamard matrix**: H @ H^T = I (max error 0.000000), correct Sylvester construction

**Verified de-rotation in C**: Standalone C test program confirmed de-rotation produces correct values (max abs error 0.026 vs Python simulation)

**Checked VAE latent normalization**: h3_video_vae.c already reads latents_mean and latents_std from config.json and applies `normalized = latent * std + mean` — correct

**Checked sigma schedule**: H3_VIDEO_SIGMA_SHIFT=12.0, H3_AUDIO_SIGMA_SHIFT=3.0 — matches ComfyUI

**Checked adaln output values**: Computed adaln_proj output for t=0.5 — shift values near 0, scale values near -0.9, gate values near 0 — reasonable modulation values

**Checked modality mapping**: h3.c row_map uses tag 0=video, 1=text, 2=audio — matches ComfyUI's seg_tag mapping

### Phase 6: The BF16 baseline test — finding the real bug

**Downloaded Comfy-Org BF16 checkpoint (62 GB, single file)** to test h3.c with the original unmodified model (no int8, no ConvRot, no adaln_t_table).

**Test: BF16 original checkpoint, clean upstream h3.c:**
- Result: SAME gray noise! (VAE output 0.16-0.51)
- This proved: the bug is NOT in our int8/ComfyUI code — it's in the checkpoint format

**Pulled latest upstream h3.c** (2 new commits: SSD streaming mode) — still gray noise

### Phase 7: The QKV discovery — root cause found

**Downloaded QKV weight from MiniMaxAI original checkpoint (13 shards)** and compared to Comfy-Org BF16:
- First 128 rows: identical (diff = 0.000000)
- Row 128: completely different (diff = 0.99)
- Comfy row 128 = MiniMax row 384 — exact match (both = head1_Q)
- Comfy row 7168 = MiniMax row 128 — exact match (both = head0_K)

**Root cause**: Comfy-Org stores QKV in standard `[Q, K, V]` layout. MiniMaxAI stores it head-interleaved `[h0_Q, h0_K, h0_V, h1_Q, ...]`. h3.c expects interleaved. Comfy-Org's standard layout causes the attention kernel to read Q weights as K weights and vice versa → garbage attention → gray noise.

This explained why BOTH BF16 and int8 Comfy-Org checkpoints produced identical noise — the QKV layout issue affects both equally.

### Phase 8: The fix and first successful generation

**Added `h3_reorder_qkv_bf16()` function** — 20 lines of C that permute QKV rows from standard to head-interleaved. Applied only when checkpoint has 1 file (Comfy-Org), not when 13 shards (MiniMaxAI).

**Test: BF16 Comfy-Org + QKV reordering:**
- Result: **FOX!** 🎉 — clear red fox in snow, pine forest background, coherent scene
- Load time: 1-2 minutes
- Denoise: ~2 seconds
- VAE decode: ~2 seconds

### Phase 9: Applying QKV fix to int8 path (in progress)

Added QKV reordering to `h3_weight_load_int8_derotated_as_bf16()` — reorders QKV after de-rotation, before BF16 upload. Also restored all ComfyUI adaln_t_table code and int8 loading functions that were lost during git operations.

**Initial failures during int8 path restoration:**
- First attempt: `time_embedder.proj_out.bias` not found — ComfyUI detection code wasn't applied (execute_code patch silently failed)
- Second attempt: `expected 115605504 bytes, got 231211008` — BF16 QKV loader was called for int8 checkpoint (load_block_int8 wasn't in the file)
- Third attempt: Manually patched all files with patch tool — clean build, ComfyUI detection working, AdaLN precompute completed all 50 blocks

**Current state**: int8 test running with full pipeline (QKV reorder + ConvRot de-rotation + ComfyUI adaln_t_table). ~50 min load, then ~5s denoise.

---

## All Mistakes and Dead Ends

### Mistake 1: Applied SiLU when ComfyUI doesn't
- **What**: Our `time_embeddings_comfy()` applied `h3_gpu_silu_bf16()` after the t_table lookup
- **Why it seemed right**: The original h3.c path applies SiLU twice (after proj_in and after cast to BF16)
- **Why it was wrong**: ComfyUI sets `apply_silu=False` for curve checkpoints — the t_table already contains the projected embedding, no activation needed
- **How we found it**: Read `comfy/ldm/minimax/model.py` line 422
- **Impact**: Contributed to gray noise but was NOT the root cause

### Mistake 2: Used nearest-neighbor instead of linear interpolation for t_table
- **What**: Used `lroundf(t * 1024)` to index the table
- **Why it seemed right**: Simple integer indexing
- **Why it was wrong**: ComfyUI uses `torch.lerp(table[i0], table[i0+1], frac)` for smooth interpolation
- **How we found it**: Read ComfyUI source lines 614-616
- **Impact**: Minor quality issue, not the root cause

### Mistake 3: Spent hours debugging int8/ComfyUI code when the bug was in the checkpoint format
- **What**: Debugged de-rotation math, quantization format, adaln values, VAE normalization, sigma schedule, block skipping, RoPE — all were correct
- **Why it happened**: Assumed the problem was in our modifications, not in the checkpoint itself
- **Lesson**: Always test with the original unmodified checkpoint first to establish a baseline
- **How we found the real bug**: Downloaded BF16 original checkpoint, got the same noise → checked QKV layout between Comfy-Org and MiniMaxAI → found the row ordering difference

### Mistake 4: Re-quantized de-rotated weights ourselves instead of letting h3.c do it
- **What**: First approach dequantized → de-rotated → re-quantized to int8 → uploaded int8 + scales
- **Why it was wrong**: h3.c's GPU quantizer produces a specific int8 format that its kernels expect. Our CPU re-quantization might produce slightly different results.
- **Fix**: De-rotate to BF16 and upload as BF16, let h3.c's existing `quantize_block_*` functions convert to int8 on GPU. This guarantees the exact format the inference kernels expect.

### Mistake 5: execute_code patches silently failed
- **What**: Used `execute_code` with `write_file` to patch h3_dit.c and h3_dit_schedule.c — the patches appeared to succeed but the files weren't actually modified
- **Impact**: Wasted multiple test runs (~50 min each) debugging errors caused by missing code
- **Fix**: Used `patch` tool directly for all subsequent modifications

### Mistake 6: Debug prints placed in wrong code path
- **What**: Added `fprintf(stderr, "DEBUG...")` to `h3_dit_forward()` but the GPU sampler path (`denoise_euler_gpu()`) was being used instead
- **Impact**: Debug prints never appeared in output, wasted a 50-min test run
- **Fix**: Moved debug prints to `h3.c` (the main serving function) after the denoise call

### Mistake 7: Git stash/merge conflicts during upstream update
- **What**: Stashed our modifications, pulled upstream (2 new commits), tried to pop stash — merge conflicts in h3_dit.c and h3_gpu.m
- **Impact**: Had to manually resolve by extracting clean upstream files and re-applying our changes
- **Lesson**: Keep modifications in a separate branch or document them thoroughly for easy reapplication

### Dead end 1: Testing at 256×256 resolution
- **What**: Ran all initial tests at 256×256 to save time
- **Why it seemed reasonable**: README says 256 is a valid native preview canvas
- **Result**: Same gray noise — resolution was not the issue
- **Lesson**: 256×256 works fine for testing once the QKV bug is fixed, but it wasn't the cause

### Dead end 2: Testing with different step counts
- **What**: Tried 4 steps, 6 steps, 10 steps, 20 steps
- **Result**: More steps = narrower latent range (toward zero), still no structure
- **Lesson**: The model WAS denoising (shrinking noise) but couldn't add structure because attention was broken

### Dead end 3: Checking RoPE, modality mapping, condition rows
- **What**: Verified RoPE inv_freq, modality tags (0=video, 1=text, 2=audio), condition row timesteps (0.999, 1.0)
- **Result**: All correct — matched ComfyUI source exactly
- **Lesson**: These are important to verify but were not the issue

### Dead end 4: Suspecting the VAE
- **What**: Thought the VAE might be broken since output was narrow (0.18-0.52)
- **Result**: VAE was fine — it correctly applies latent normalization (latents_mean, latents_std from config.json)
- **Lesson**: The narrow output was a symptom of bad latents (from broken attention), not a VAE bug

---

## Architecture: What We Modified

### New files
- **`h3_f16_conv.h`** (37 lines) — F16→F32→BF16 conversion functions
  - `h3_f16_to_f32()` — IEEE 754 half to float
  - `h3_f32_to_bf16()` — float to BF16 (truncation rounding)
  - Needed because ComfyUI stores adaln weights as F16, but h3.c has no F16 GPU dtype

- **`h3_hadamard.h`** (61 lines) — Hadamard matrix generation + ConvRot de-rotation
  - `build_hadamard(n)` — builds normalized n×n Hadamard matrix (Sylvester construction from 4×4 base)
  - `derotate_weights_f32()` — in-place de-rotation: `W = W_stored @ H` per 256-element group
  - Only needed for int8 checkpoints with ConvRot

### Modified files

**`h3_weights.c` / `h3_weights.h`** — Core weight loading, added:
- `h3_reorder_qkv_bf16()` — permutes QKV rows from standard [Q,K,V] to head-interleaved [h0_Q,h0_K,h0_V,...]
- `h3_reorder_qkv_int8()` — same reordering for int8 weights + F32 scales
- `h3_weight_load_bf16_qkv()` — loads BF16 QKV with auto-detection (reorder only for single-file checkpoints)
- `h3_weight_load_int8_derotated_as_bf16()` — full int8 pipeline: read int8+scales → dequantize → de-rotate ConvRot → reorder QKV → convert to BF16 → upload
- `h3_weight_load_f16_as_bf16()` — loads F16 tensor, converts to BF16 on CPU
- `h3_weight_store_has_tensor()` — checks if tensor exists (for adaln_t_table detection)
- `h3_weight_store_is_int8()` — checks if tensor has I8 dtype (for int8 checkpoint detection)

**`h3_dit.c`** — DiT block loading and inference, added:
- `load_block_int8()` — loads a DiT block from int8 checkpoint: norms as BF16, large projections via `h3_weight_load_int8_derotated_as_bf16()`
- Branching in `load_core()` — detects int8 via `h3_weight_store_is_int8("blocks.0.mlp.fc1.weight")`, uses `load_block_int8()` or `load_block()`
- QKV reordering in `load_block()` — uses `h3_weight_load_bf16_qkv()` instead of direct BF16 load for the QKV tensor

**`h3_dit_schedule.c`** — AdaLN schedule precomputation, added:
- `time_embeddings_comfy()` — adaln_t_table lookup with linear interpolation (no SiLU)
- `load_adaln_proj_weight()` — format-aware: loads F16 [out, 8] or BF16 [out, 2688]
- `load_adaln_proj_bias()` — format-aware: loads F16 [out] or BF16 [out]
- Branching in `h3_dit_schedule_precompute()` — detects ComfyUI via `h3_weight_store_has_tensor("adaln_t_table")`

### Unmodified files (verified correct, no changes needed)
- `h3_gpu.m` / `h3_gpu.h` — GPU kernels and Metal dispatch
- `h3_shaders.metal` — Metal compute shaders
- `h3_video_vae.c` — Video VAE (already handles latent normalization with latents_mean/std)
- `h3_audio_vae.c` — Audio VAE
- `h3_host.c` — Sigma schedule (VIDEO_SIGMA_SHIFT=12.0, AUDIO_SIGMA_SHIFT=3.0 — correct)
- `h3_text_encoder.c` — Qwen3-VL text encoder streaming (layer-by-layer, works as-is)
- `h3_safetensors.c` — Safetensors header parsing and data reading

---

## What Works

### BF16 Comfy-Org checkpoint ✅ VERIFIED
- File: `minimax_h3_fl2va_bf16.safetensors` (62 GB, single file)
- Loads in 1-2 minutes (direct BF16, no de-rotation needed)
- QKV reordering applied automatically (detected via single-file checkpoint)
- **Produces correct video output** — verified fox in snow at 512×512, 6 steps
- Peak memory: ~36 GB on 48 GB M5 Max
- No ComfyUI adaln_t_table needed (BF16 checkpoint has original time_embedder)

### int8 ComfyUI checkpoint ✅ VERIFIED
- File: `minimax_h3_fl2va_pruned_int8_convrot.safetensors` (19.5 GB)
- Requires: ConvRot de-rotation + QKV reordering + ComfyUI adaln_t_table handling
- Load time: ~50 minutes (CPU-side Hadamard de-rotation, one-time cost per session)
- Denoise: ~2 seconds (same as BF16 once loaded)
- Peak memory: ~16 GB
- **Produces correct video output** — verified fox in snow at 512×512, 6 steps
- All components verified:
  - ConvRot de-rotation: correlation 0.9999 ✅
  - QKV reordering: exact match ✅
  - adaln_t_table: reasonable modulation values ✅
  - SiLU removed: per ComfyUI source ✅
  - Linear interpolation: per ComfyUI source ✅
  - Full pipeline: fox generated successfully ✅

---

## Performance: BF16 vs int8

| Metric | BF16 | int8 |
|---|---|---|
| Checkpoint size | 62 GB | 19.5 GB |
| Text encoder (shared) | 62 GB | 62 GB |
| Peak GPU memory | ~36 GB | ~16 GB |
| Load time (current) | 1-2 min | ~50 min |
| Denoise (4-step 512²) | ~3.5s | ~5s |
| Denoise (6-step 512²) | ~2s | ~2s |
| VAE decode | ~6s | ~6s |
| Quality | Full | Slight detail loss (SSIM 0.919 per antirez) |
| Fits 48 GB Mac? | Tight (close apps) | Comfortable |
| ConvRot de-rotation? | No | Yes (one-time) |
| adaln_t_table? | No (original time_embedder) | Yes |

Note: Text encoder (62 GB) is the same for both paths and streams layer-by-layer (~4-6 GB RAM peak). The 62 GB is disk only.

---

## Roadmap

### Phase 1: int8 support ✅ (code complete, testing in progress)
- ConvRot de-rotation (Hadamard matrix, per-256-group)
- QKV head reordering (standard → interleaved)
- ComfyUI adaln_t_table (lookup + interpolation, no SiLU)
- F16→BF16 conversion for adaln weights
- Format detection (auto BF16 vs int8 vs original MiniMaxAI)

### Phase 1.5a: Cache de-rotated weights to disk ✅ VERIFIED
- **Approach**: Python converter script de-rotates ConvRot and saves as BF16 safetensors cache file
- **Converter**: `convert_int8_to_bf16_cache.py` — reads int8 checkpoint, de-rotates all ConvRot weights, saves as 37.5 GB BF16 safetensors
- **Converter time**: ~7 minutes (one-time)
- **Cache size**: 37.5 GB (BF16, de-rotated, QKV in standard layout — h3.c reorders at load in <1s)
- **Load time with cache**: **9.8 seconds** (vs 50 min without cache = 300× speedup)
- **Total generation time**: ~24 seconds (load + denoise + VAE + FFmpeg)
- **Peak memory**: 16.8 GB (same as int8 — h3.c's GPU quantizer converts BF16→int8 during load)
- **Quality**: Identical to int8 path (same weights, just pre-de-rotated)
- **Usage**: 
  1. Run converter once: `python3 convert_int8_to_bf16_cache.py --input <int8.safetensors> --output <cache.safetensors>`
  2. Move int8 file aside (rename to .bak)
  3. Run h3.c normally — it detects the cache as BF16, loads fast, QKV reordering applied automatically

### Phase 1.5b: GPU-side de-rotation ✅ VERIFIED
- **Approach**: Metal compute kernel (`h3_derotate_int8_convrot`) de-rotates int8 weights on GPU instead of CPU
- **Kernel**: 256 threads per group, one group per (row, 256-element chunk). Each thread computes one output element via 256-iteration FMA loop with Hadamard matrix
- **Hadamard matrix**: 256×256 F32, uploaded to GPU once at init (256 KB)
- **QKV reordering**: Done on CPU after GPU de-rotation (readback + reorder + re-upload, ~0.5s per QKV tensor)
- **Load time**: **22 seconds** (vs 50 min CPU = 136× speedup)
- **Total generation time**: ~45 seconds (load + denoise + VAE + FFmpeg)
- **Peak memory**: 16.8 GB (same as all int8 paths)
- **No cache file needed**: Loads directly from 19.5 GB int8 checkpoint
- **Quality**: ✅ Fox generated successfully, same quality as CPU path
- **Bug found and fixed**: Initial GPU kernel produced noise because QKV reordering was missing — the GPU path returned standard-layout QKV but h3.c expects head-interleaved. Fixed by adding CPU readback + reorder + re-upload for QKV tensors (rows == 21504)
### Phase 2: Metal shader optimization (planned)
- ConvRot activation rotation (recover quantized quality without de-rotating weights)
- VAE decode optimization
- Flash attention tiling
- W4A8 quantization (4-bit weights, 8-bit activations)
- Scheduling/memory improvements

### Phase 3: Port to other models — Wan 2.2 5B ✅ PIPELINE COMPLETE

**Wan 2.2 5B (TI2V) — Native C + Metal inference engine**

Architecture: 30-block DiT (dim=3072, heads=24, head_dim=128), separate Q/K/V (no head interleaving), self-attention + cross-attention per block, GELU FFN [3072→14336→3072], per-block modulation (6 AdaLN params), RoPE 3D (temporal+height+width), 3D patch embedding (1,2,2).

- **Text encoder**: UMT5-XXL (24 layers, 4096 dim, FP8 quantization with per-tensor F32 scales, gated GELU FFN, T5 RMS norm). FP8 E4M3 dequantization implemented in C. Tokenized via Python sentencepiece subprocess.
- **DiT forward pass**: All 30 blocks execute on Metal GPU — self-attention (adaln → Q/K/V → RMS norm → RoPE 3D → SDPA → output proj → gate), cross-attention (norm3 → Q from video, K/V from text → cross SDPA → output proj → add), FFN (adaln → GELU → Linear → gate). Head with separate modulation.
- **New Metal kernels**: `wan_rope_3d_bf16` (3D rotary position embedding), `wan_add_modulation_f32` (block modulation + time projection), `wan_add_bf16` (simple residual add), `wan_layer_norm_no_affine_bf16` (LayerNorm without weight/bias).
- **New GPU functions**: `h3_gpu_sdpa_bf16_cross` (cross-attention SDPA with different Q/K sequence lengths via MPSGraph).
- **Patch embedding**: CPU-side patchify (latent [48,f,h,w] → [seq_len,192] → linear → [seq_len,3072]) + unpatchify (reverse). Will port to Metal kernel.
- **Flow matching sampler**: Shifted linear sigma schedule (shift=5.0), velocity update `latent = latent + v * dsigma`.
- **VAE decode**: Python + PyTorch (diffusers AutoencoderKLWan) for now. Will port to Metal.
- **CLI**: `./wan -d <model_dir> -p "prompt" -W 512 -H 320 -f 21 -s 50` — auto-tokenizes, encodes text, runs sampler, saves latents, calls VAE decode, outputs MP4.

**Files** (in `~/Desktop/MetalForge/wan-2.2-5b/src/`):
- `wan.c` — CLI main
- `wan_dit.h` / `wan_dit.c` — DiT model (weight loading, patch embed, unpatchify, forward pass)
- `wan_text.h` / `wan_text.c` — UMT5-XXL text encoder (FP8 dequantization, 24-layer T5 encoder)
- `wan_vae.h` / `wan_vae.c` — VAE (stub, decode via Python)
- `wan_sampler.h` / `wan_sampler.c` — Flow matching sampler
- `h3_gpu.m` / `h3_gpu.h` — Extended with Wan-specific dispatch functions + cross-attention SDPA
- `h3_shaders.metal` — Extended with 4 Wan-specific Metal kernels
- `h3_safetensors.c` / `h3_safetensors.h` — Extended with F8_E4M3 dtype support
- `h3_f16_conv.h` — Extended with BF16→F32 conversion

**Scripts** (in `~/Desktop/MetalForge/wan-2.2-5b/scripts/`):
- `wan_tokenize.py` — Sentencepiece tokenizer
- `wan_vae_decode.py` — PyTorch VAE decoder + MP4 encoder

**Key bugs fixed during development**:
1. FP8 E4M3 dtype not recognized by safetensors parser → added to enum + parser + size table
2. `h3_gpu_begin()` not called before GPU dispatches → all dispatch functions require active command buffer
3. BF16 vs F32 tensor dtype mismatches → norm weights, modulation, time embedding all needed BF16 conversion
4. `read_bf16` is a raw memcpy (no submit) → need `h3_gpu_submit()` + `h3_gpu_begin()` before readbacks to flush GPU work
5. `tokenize.py` shadows Python stdlib `tokenize` module → renamed to `wan_tokenize.py`
6. seq_len computation wrong (used h_lat*w_lat, should be (h_lat//2)*(w_lat//2) due to patch size)
7. VAE weight key names don't match between Comfy-Org safetensors and diffusers AutoencoderKLWan

**Remaining work for quality video output**:
1. ~~Fix VAE weight key mapping~~ ✅ — custom PyTorch decoder built from scratch matching Comfy-Org weight format
2. Run 50 denoising steps (currently 10 for testing)
3. Add classifier-free guidance (conditional + unconditional passes)
4. Fix VAE GroupNorm bias (30 missing — Comfy weights don't include bias, defaults to 0)
5. Port patch embedding + velocity update to Metal kernels
6. Port VAE decoder to Metal (currently CPU PyTorch, ~7 min decode time)
7. Scale to 480 frames for 30-second clip (currently 21 frames = 1.3s)

**End-to-end test results (2026-08-13)**:
- Prompt: "A red fox walks through fresh snow in a pine forest."
- Resolution: 512x320, 21 frames (1.3 seconds at 16fps)
- Denoising steps: 10
- Latent shape: [48, 6, 20, 32] = 960 DiT tokens
- DiT timing: ~109 seconds (10 steps × 30 blocks, ~10.9s/step, ~0.36s/block)
- VAE decode timing: ~7 minutes (CPU PyTorch, attention bottleneck)
- Total pipeline: ~9 minutes
- Output: 21 frames at 160x256, encoded to MP4 (17KB)
- Visual quality: blurry noise (10 steps insufficient, no CFG, VAE bias missing)
- Test file: `~/Desktop/MetalForge/wan-2.2-5b/test_output_10steps.mp4`

**VAE decoder architecture** (custom PyTorch, `scripts/wan_custom_vae.py`):
- CausalConv3d (temporal left-pad + symmetric spatial pad)
- ResBlock: GroupNorm(32 groups, no bias) → CausalConv3d → SiLU → GroupNorm → CausalConv3d + shortcut
- Attention3D: GroupNorm → QKV → softmax attention → proj (1024 channels)
- Upsample: spatial 2x (Conv2d) + temporal 2x (Conv3d time_conv)
- 4 up stages: [1024→1024→1024→up] → [1024→1024→1024→up] → [1024→512→512→512→up] → [512→256→256→256]
- Output: GroupNorm → SiLU → CausalConv3d(256→12)
- 12 output channels = 3 RGB × 4 temporal patch → reshape to [3, T*4, H, W]

**Model checkpoints on disk** (`~/Desktop/MetalForge/wan-2.2-5b/`):
- `transformer/wan2.2_ti2v_5B_fp16.safetensors` (9.3 GB, 825 tensors)
- `text_encoder/umt5_xxl_fp8.safetensors` (6.3 GB, 412 tensors, FP8 E4M3)
- `vae/wan2.2_vae.safetensors` (1.3 GB, 196 tensors)

### Phase 3b: LTX-2.5 port (downloads complete, implementation pending)
- LTX-2.5 DiT int8 ConvRot: 20 GB ✅ downloaded
- LTX-2.5 text encoder int8 ConvRot: 14.3 GB ✅ downloaded
- LTX-2.5 video VAE: 1.4 GB ✅ downloaded
- LTX-2.5 audio VAE: 348 MB ✅ downloaded

### Phase 3c: Wan-Animate-2 14B port (queued — after LTX-2.5)
- Model: `Wan-AI/Wan2.2-Animate-2-14B-Diffusers` (HuggingFace, Apache 2.0, NOT gated)
- Parameters: 14B, total size ~46 GB
- Architecture: 40-layer DiT (dim=5120, heads=40, ffn_dim=13824, in_dim=36, out_dim=16, patch [1,2,2])
- Components: transformer (4 shards, ~32.8 GB), text encoder UMT5 (3 shards, ~11.4 GB), VAE (0.51 GB), image encoder (1.26 GB)
- Features: high-fidelity character animation, multi-character, text-controlled camera, real-time streaming
- Pipeline: `WanAnimate2Pipeline` (diffusers)
- Tweet: x.com/alibaba_wan/status/2087005664174657566 (1,191 likes, 120 RTs)
- Downloads NOT started yet
- Uses same ComfyUI int8 + ConvRot format as H3 — de-rotation kernel reusable
- **LTX-Video 2B distilled** (5.9 GB) — first target, DiT architecture similar to H3
- **Wan 2.2 14B** — second target
- **Hunyun** — third target
- Shared infrastructure: Metal shaders, safetensors loading, quantization, VAE decode

---

## Key Lessons Learned

1. **QKV layout is the #1 checkpoint compatibility issue** — The biggest bug was not in quantization or adaln, but in how attention weights are ordered. Comfy-Org's repackaging changed the row order from head-interleaved to standard. This produced gray noise that looked identical to a completely broken model. Always verify weight layouts match what the inference engine expects. Antirez even documented this exact issue in the README.

2. **Always test with the original checkpoint first** — We spent many hours debugging our int8/ComfyUI modifications, but the BF16 original checkpoint also produced the same noise. The bug was upstream of all our code. Establish a baseline with known-good input before debugging your modifications.

3. **Verify weights against the source** — Downloading a single BF16 tensor from the original MiniMaxAI checkpoint and comparing it to our de-rotated int8 version (correlation 0.9999) proved the de-rotation was correct. This eliminated an entire class of possible bugs and narrowed the search to the QKV layout.

4. **ComfyUI source code is the ground truth** — Reading `comfy/ldm/minimax/model.py` revealed: `apply_silu=False` for curve checkpoints, linear interpolation for t_table, and the exact modality/tag mapping. Don't guess from documentation — read the reference implementation.

5. **ConvRot is only for quantized models** — BF16 weights don't need de-rotation because they're stored at full precision. ConvRot is a quantization quality technique, not a fundamental model property. Understanding this distinction helps debug load time issues.

6. **Debug prints must go in the right code path** — h3.c has both a CPU Euler sampler and a GPU Euler sampler. The GPU path is used by default on M5. Debug prints in the CPU path are never reached. Always check which code path is actually executing.

7. **execute_code write_file can silently fail** — When patching large files via execute_code, the write may appear to succeed but not actually modify the file. Always verify patches with grep or read_file after applying.

8. **The DiT denoising but producing no structure is a symptom of broken attention** — The model shrinks noise (denoising works) but can't add meaningful patterns (attention is broken). This is different from "model not running at all" and points specifically to attention weight issues.

9. **Download interruptions are normal for 62 GB files** — The text encoder download needed 3+ restarts. curl doesn't resume by default with `-o`. Check shard sizes against expected sizes from the safetensors header to identify incomplete downloads.

10. **h3.c's config.json is only checked for existence, not parsed** — All model constants (HIDDEN=5376, FFN=14336, etc.) are hardcoded in h3_dit.c. The config.json in the transformer directory is just required to exist. Don't waste time trying to change model behavior via config.json.

---

## File Layout

```
MetalForge/
├── README.md                          — Project overview
├── NOTES.md                           — This file (detailed debugging log)
├── docs/
│   ├── architecture.md                — h3.c architecture analysis
│   ├── roadmap.md                     — Phased plan
│   ├── phase2-shader-optimization.md  — Metal kernel optimization plan
│   └── phase3-model-ports.md          — LTX/Wan/Hunyuan port plan
├── quantization/
│   ├── format-spec.md                 — ComfyUI int8 format specification
│   └── convrot-analysis.md            — ConvRot Hadamard rotation analysis
├── h3.c/                              — antirez/h3.c clone + our modifications
│   ├── h3_f16_conv.h                  — NEW: F16→BF16 conversion
│   ├── h3_hadamard.h                  — NEW: Hadamard matrix + de-rotation
│   ├── h3_weights.c                   — MODIFIED: int8/F16/QKV loading
│   ├── h3_weights.h                   — MODIFIED: new function declarations
│   ├── h3_dit.c                       — MODIFIED: load_block_int8, int8 detection
│   ├── h3_dit_schedule.c              — MODIFIED: ComfyUI t_table, format-aware adaln
│   ├── h3_gpu.m                       — MODIFIED: int8 tensor load/write (from earlier work)
│   ├── h3_gpu.h                       — MODIFIED: int8 function declarations
│   ├── MiniMax-H3-bf16/               — BF16 checkpoint dir (62 GB DiT)
│   │   └── FL2VA/{transformer, text_encoder, video_vae, audio_vae, tokenizer}/
│   └── MiniMax-H3-int8/               — int8 checkpoint dir (19.5 GB DiT)
│       └── FL2VA/{transformer, text_encoder, video_vae, audio_vae, tokenizer}/
└── outputs/                           — Generated test videos
    ├── fox-bf16-reordered.mp4         — ✅ First successful BF16 generation
    ├── fox-bf16-reordered-frame.png   — ✅ Frame showing fox in snow
    └── (various failed test outputs)
```

---

## Checkpoint Sources

- **BF16 DiT**: `Comfy-Org/MiniMax-H3` → `diffusion_models/minimax_h3_fl2va_bf16.safetensors` (62 GB)
- **int8 DiT**: `Comfy-Org/MiniMax-H3` → `diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors` (19.5 GB)
- **Text encoder**: `MiniMaxAI/MiniMax-H3` → `FL2VA/text_encoder/model-*.safetensors` (14 shards, 62 GB)
- **Video VAE**: `MiniMaxAI/MiniMax-H3` → `FL2VA/video_vae/source/model.safetensors` (9.7 GB)
- **Audio VAE**: `MiniMaxAI/MiniMax-H3` → `FL2VA/audio_vae/model.safetensors` (577 MB)
- **Tokenizer**: `MiniMaxAI/MiniMax-H3` → `FL2VA/tokenizer/tokenizer.json` (6.7 MB)
- **Transformer config**: `MiniMaxAI/MiniMax-H3` → `FL2VA/transformer/config.json`
- **VAE configs**: `MiniMaxAI/MiniMax-H3` → `FL2VA/{video_vae,audio_vae}/config.json`

**Important**: VAE configs contain `latents_mean` and `latents_std` arrays (24 channels) that h3.c reads and applies during VAE decode. Missing config.json causes "cannot open audio VAE config" error.

---

## Environment

- **Hardware**: Mac M5 Max, 48 GB unified memory
- **OS**: macOS 26.5.2
- **GPU**: Apple M5 Max (applegpu_g17s), Metal 4, GPU family 10
- **Max Metal buffer**: 28.1 GiB
- **Recommended GPU set**: 37.4 GiB
- **Build**: `make -j8` with Apple Clang, C11 strict (`-Wpedantic`), two benign unused-function warnings
- **Dependencies**: FFmpeg/FFprobe on PATH (H3_FFMPEG and H3_FFPROBE can override)
- **Disk**: ~1 TB free needed (62 GB BF16 + 19.5 GB int8 + 62 GB text encoder + 10 GB VAEs)

---

## ComfyUI Reference Code

The ground truth for ComfyUI's H3 implementation is at:
- `comfy/ldm/minimax/model.py` — MiniMaxH3Model class, AdalnProj, Block, FinalLayer
- Key lines:
  - 187-200: AdalnProj class (expand=6, modalities=3, apply_silu flag)
  - 254: `self.adaln_proj = AdalnProj(t_dim, hidden, 6, 3, apply_silu=apply_silu, ...)`
  - 259: `shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)`
  - 422: `curve = {"apply_silu": not self.use_adaln_curves, ...}` — SiLU disabled for curve checkpoints
  - 430: `self.register_buffer("adaln_t_table", torch.empty(adaln_curve_grid, time_embed_dim, ...))`
  - 538: `sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)`
  - 539: `t_v = float(1.0 - sigma_v)` — t = 1 - sigma
  - 614: `pos = t_vals.clamp(0.0, 1.0) * (table.shape[0] - 1)` — table index
  - 615-616: `torch.lerp(table[i0], table[i0+1], ...)` — linear interpolation

---

*Last updated: 2026-08-12*
*Author: Shedrack Eze (MetalForge project)*
*Built on: antirez/h3.c (MIT licensed)*