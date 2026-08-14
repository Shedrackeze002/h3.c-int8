#!/usr/bin/env python3
"""
Phase 1.5a: Convert ComfyUI int8 ConvRot checkpoint → BF16 de-rotated cache.

This script does the one-time de-rotation (ConvRot undone) that h3.c
currently does on every load (~50 min). The output is a BF16 safetensors
file that h3.c can load directly in 1-2 minutes using the existing BF16
path. This script does NOT reorder QKV rows (see bullets below).

The cache file has:
- De-rotated BF16 weights (ConvRot undone, so weights are in original orientation)
- QKV rows in standard [Q,K,V] layout, NOT pre-reordered. h3.c's existing
  BF16 loader detects single-file checkpoints and reorders to head-interleaved
  at load time, so the cache does not need to pre-reorder QKV rows.
- All small weights (norms, adaln, patch_proj) copied from the int8 checkpoint
- adaln_t_table and F16 adaln weights copied from the int8 checkpoint
- Metadata flag: {"metalforge_cache": "true"} written to the file header. Note:
  h3.c currently skips `__metadata__` in its safetensors parser, so this flag is
  not consumed by h3.c — it is informational only.

Usage:
    python3 convert_int8_to_bf16_cache.py \
        --input /path/to/minimax_h3_fl2va_pruned_int8_convrot.safetensors \
        --output /path/to/minimax_h3_fl2va_derot_bf16_cache.safetensors

After conversion, run h3.c with the cache file:
    ./h3 -d ./MiniMax-H3-int8 --transformer-file minimax_h3_fl2va_derot_bf16_cache.safetensors ...
"""

import json
import struct
import os
import sys
import argparse
import numpy as np
from pathlib import Path

CONVROT_GROUPSIZE = 256
HEADS = 56
HEAD_DIM = 128
QKV_ROWS = HEADS * HEAD_DIM  # 7168 per Q/K/V

def build_hadamard(n):
    """Build normalized Hadamard matrix of size n (Sylvester construction from 4x4)."""
    h4 = np.array([[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]], dtype=np.float64)
    H = h4.copy()
    while H.shape[0] < n:
        H = np.kron(H, h4)
    H = H / np.sqrt(n)
    return H.astype(np.float32)

def derotate_weights(w_f32, cols):
    """De-rotate ConvRot: W = W_stored @ H per 256-element group along columns."""
    H = build_hadamard(CONVROT_GROUPSIZE)
    n_groups = cols // CONVROT_GROUPSIZE
    # Reshape to [rows, n_groups, group_size] and apply H
    w_grouped = w_f32.reshape(w_f32.shape[0], n_groups, CONVROT_GROUPSIZE)
    w_derot = np.einsum('rgi,ij->rgj', w_grouped, H)
    return w_derot.reshape(w_f32.shape[0], cols)

def reorder_qkv_standard_to_interleaved(w, rows, cols):
    """Reorder QKV from standard [Q,K,V] to head-interleaved [h0_Q,h0_K,h0_V,...]."""
    result = np.empty_like(w)
    for head in range(HEADS):
        for qkv in range(3):
            std_start = qkv * QKV_ROWS + head * HEAD_DIM
            inter_start = head * (3 * HEAD_DIM) + qkv * HEAD_DIM
            result[inter_start:inter_start + HEAD_DIM] = w[std_start:std_start + HEAD_DIM]
    return result

def is_qkv_tensor(name):
    """Check if this is a QKV projection weight that needs reordering."""
    return name.endswith("attn.qkv_proj.weight")

def is_convrot_weight(name):
    """Check if this tensor has ConvRot applied (all large projections in int8 checkpoint)."""
    # ConvRot is applied to: qkv_proj, out_proj, fc1, fc2 weights
    # These are the large matrices. Norms, biases, adaln, etc are NOT ConvRot'd.
    suffixes = [
        "attn.qkv_proj.weight",
        "attn.out_proj.weight",
        "mlp.fc1.weight",
        "mlp.fc2.weight",
    ]
    return any(name.endswith(s) for s in suffixes)

def main():
    parser = argparse.ArgumentParser(description="Convert int8 ConvRot checkpoint to BF16 cache")
    parser.add_argument("--input", required=True, help="Input int8 safetensors file")
    parser.add_argument("--output", required=True, help="Output BF16 safetensors file")
    args = parser.parse_args()

    input_path = args.input
    output_path = args.output

    if not os.path.exists(input_path):
        print(f"Error: input file not found: {input_path}")
        sys.exit(1)

    print(f"Reading header from: {input_path}")
    with open(input_path, 'rb') as f:
        header_len = struct.unpack('<Q', f.read(8))[0]
        header_bytes = f.read(header_len)

    header = json.loads(header_bytes)
    tensor_names = {k: v for k, v in header.items() if k != '__metadata__'}
    print(f"  {len(tensor_names)} tensors found")

    # Separate tensors by type
    int8_weights = {}  # name -> {weight: I8, scale: F32}
    other_tensors = {}  # name -> {dtype, shape, data}

    for name, info in tensor_names.items():
        if name.endswith('_scale'):
            continue  # handle with weight
        if name.endswith('comfy_quant'):
            continue  # skip metadata

        if info['dtype'] == 'I8':
            scale_name = name + '_scale'
            if scale_name in tensor_names:
                int8_weights[name] = {
                    'weight_info': info,
                    'scale_info': tensor_names[scale_name]
                }
            else:
                print(f"  WARNING: no scale found for {name}")
        else:
            other_tensors[name] = info

    print(f"  int8 ConvRot weights: {len(int8_weights)}")
    print(f"  other tensors: {len(other_tensors)}")

    # Build output header and data
    output_tensors = {}
    output_data = b''

    # Process each tensor
    data_offset_base = 8 + 0  # will be filled after header is built

    # First pass: compute all output data and collect tensor info
    tensor_entries = []

    with open(input_path, 'rb') as f:
        f.seek(8 + header_len)

        for name, info in sorted(tensor_names.items()):
            if name.endswith('_scale') or name.endswith('comfy_quant'):
                continue

            dtype = info['dtype']
            shape = info['shape']
            data_start = info['data_offsets'][0]
            data_end = info['data_offsets'][1]
            data_size = data_end - data_start

            # Read raw data
            f.seek(8 + header_len + data_start)
            raw = f.read(data_size)

            if dtype == 'I8' and name in int8_weights:
                # De-quantize, de-rotate, reorder QKV, convert to BF16
                scale_name = name + '_scale'
                scale_info = int8_weights[name]['scale_info']
                f.seek(8 + header_len + scale_info['data_offsets'][0])
                scale_raw = f.read(scale_info['data_offsets'][1] - scale_info['data_offsets'][0])

                rows = shape[0]
                cols = shape[1] if len(shape) > 1 else 1

                w_i8 = np.frombuffer(raw, dtype=np.int8).reshape(rows, cols)
                scales = np.frombuffer(scale_raw, dtype=np.float32).reshape(rows, 1)

                # Dequantize
                w_f32 = w_i8.astype(np.float32) * scales

                # De-rotate ConvRot
                if is_convrot_weight(name) and cols >= CONVROT_GROUPSIZE:
                    print(f"  De-rotating {name} [{rows}x{cols}]...")
                    w_f32 = derotate_weights(w_f32, cols)

                # Reorder QKV: SKIP in cache — h3.c's existing BF16 loader
                # will reorder standard→interleaved automatically (single-file detection).
                # This keeps the cache compatible with h3.c without code changes.

                # Convert F32 → BF16
                # BF16 is just the upper 16 bits of F32
                w_f32_contiguous = np.ascontiguousarray(w_f32, dtype=np.float32)
                w_bf16 = w_f32_contiguous.view(np.uint32) >> 16
                w_bf16 = w_bf16.astype(np.uint16)

                bf16_bytes = w_bf16.tobytes()
                tensor_entries.append((name, 'BF16', list(shape), bf16_bytes))
                print(f"  -> {name}: BF16 {shape} ({len(bf16_bytes)/(1024*1024):.1f} MB)")

            elif dtype == 'F16':
                # Keep F16 as-is — h3.c's format-aware loader detects F16
                # and uses the ComfyUI adaln_t_table path (8-dim instead of 2688).
                tensor_entries.append((name, 'F16', list(shape), raw))

            elif dtype == 'BF16':
                # Copy BF16 as-is
                tensor_entries.append((name, 'BF16', list(shape), raw))

            elif dtype == 'F32':
                # Copy as-is (adaln_t_table, biases, etc)
                tensor_entries.append((name, 'F32', list(shape), raw))

            elif dtype == 'I8' and name not in int8_weights:
                # Non-ConvRot int8 (shouldn't happen, but handle it)
                tensor_entries.append((name, 'I8', list(shape), raw))

            else:
                tensor_entries.append((name, dtype, list(shape), raw))

    # Build safetensors output
    print(f"\nBuilding output safetensors file...")

    # Build header
    output_header = {}
    for name, dtype, shape, data in tensor_entries:
        output_header[name] = {
            'dtype': dtype,
            'shape': shape,
            'data_offsets': [0, 0]  # will be filled
        }
    output_header['__metadata__'] = {
        'metalforge_cache': 'true',
        'description': 'De-rotated BF16 cache for MetalForge/h3.c, ConvRot undone',
        'source': os.path.basename(input_path)
    }

    # Compute data offsets
    current_offset = 0
    for i, (name, dtype, shape, data) in enumerate(tensor_entries):
        output_header[name]['data_offsets'] = [current_offset, current_offset + len(data)]
        current_offset += len(data)

    header_json = json.dumps(output_header, separators=(',', ':'))
    header_bytes = header_json.encode('utf-8')
    # Pad header to 8-byte alignment (safetensors spec requires this)
    padding = (8 - len(header_bytes) % 8) % 8
    header_bytes += b' ' * padding

    # Write output file
    print(f"Writing to: {output_path}")
    total_size = 8 + len(header_bytes) + current_offset
    print(f"  Total size: {total_size / (1024*1024*1024):.1f} GB")

    with open(output_path, 'wb') as f:
        f.write(struct.pack('<Q', len(header_bytes)))
        f.write(header_bytes)
        for name, dtype, shape, data in tensor_entries:
            f.write(data)

    print(f"\nDone! Cache file written to: {output_path}")
    print(f"  Size: {os.path.getsize(output_path) / (1024*1024*1024):.1f} GB")
    print(f"\nTo use with h3.c, update the transformer directory to point to this file.")
    print(f"The cache has ConvRot de-rotated. QKV is NOT pre-reordered (h3.c handles it).")

if __name__ == '__main__':
    main()