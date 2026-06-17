"""Standalone parity harness for the MSA block-skip flash-decode Metal kernel.

Mirrors the EXACT math of MiniMaxAttention._sparse_decode_attention's fast path
(language.py:1176-1203) so the kernel can be iterated in isolation before wiring
into the model. Reference = gather (_msa_decode_gather_compiled) + SDPA.

Run: PYTHONPATH=/private/tmp/m3-fix python3 msa_kernel_parity.py
"""

import argparse

import mlx.core as mx
import numpy as np

from mlx_vlm.models.minimax_m3_vl.msa_decode_kernel import (
    msa_blockskip_flash_decode,
)


def reference_fast_path(q, keys, values, sel, total_len, block_size, scale, index_heads, K):
    """Exact replica of the fast path: gather selected blocks over full KV, then SDPA.

    q:      [1, H, 1, D]
    keys:   [1, K, total_len, D]
    values: [1, K, total_len, D]
    sel:    [1, index_heads, 1, topk]  (int32 block ids)
    """
    B, H, L, D = q.shape
    topk = sel.shape[-1]
    selected_len = topk * block_size
    repeat = H // K

    block_offsets = mx.arange(block_size, dtype=sel.dtype)
    positions = sel[..., None] * block_size + block_offsets  # [1, ih, 1, topk, bs]
    positions = positions.reshape(B, index_heads, L, selected_len)
    if index_heads == 1 and K != 1:
        positions = mx.broadcast_to(positions, (B, K, L, selected_len))

    valid = positions < total_len
    positions = mx.minimum(positions, mx.array(total_len - 1, dtype=positions.dtype))

    gather_idx = positions[:, :, 0, :, None]
    gather_idx = mx.broadcast_to(gather_idx, (B, K, selected_len, D))
    compact_keys = mx.take_along_axis(keys, gather_idx, axis=2)
    compact_values = mx.take_along_axis(values, gather_idx, axis=2)
    compact_mask = mx.repeat(valid, repeat, axis=1)  # [1, H, 1, sel]

    return mx.fast.scaled_dot_product_attention(
        q, compact_keys, compact_values, scale=scale, mask=compact_mask
    )


def make_case(total_len, H=64, K=4, D=128, topk=16, block_size=128, index_heads=4, seed=0):
    rng = np.random.default_rng(seed)
    num_blocks = (total_len + block_size - 1) // block_size
    topk_eff = min(topk, num_blocks)

    q = mx.array(rng.standard_normal((1, H, 1, D)).astype(np.float32) * 0.1)
    keys = mx.array(rng.standard_normal((1, K, total_len, D)).astype(np.float32) * 0.1)
    values = mx.array(rng.standard_normal((1, K, total_len, D)).astype(np.float32) * 0.1)

    # Build selection: pick topk_eff distinct valid blocks per index head, ALWAYS
    # include the last (local/diagonal) block to exercise the partial-block path.
    sels = []
    last_block = num_blocks - 1
    for _ in range(index_heads):
        choices = list(rng.permutation(num_blocks)[:topk_eff])
        if last_block not in choices:
            choices[0] = last_block
        sels.append(sorted(choices))
    sel = mx.array(np.array(sels, dtype=np.int32).reshape(1, index_heads, 1, topk_eff))
    return q, keys, values, sel, num_blocks, topk_eff


def run(total_len, dtype, index_heads, seed=0, verbose=True):
    scale = 128 ** -0.5
    q, keys, values, sel, num_blocks, topk_eff = make_case(
        total_len, index_heads=index_heads, seed=seed
    )
    if dtype == mx.float16:
        q, keys, values = q.astype(dtype), keys.astype(dtype), values.astype(dtype)

    ref = reference_fast_path(
        q, keys, values, sel, total_len, 128, scale, index_heads, 4
    )
    out = msa_blockskip_flash_decode(
        q, keys, values, sel, total_len, block_size=128, scale=scale
    )
    mx.eval(ref, out)
    ref_np = np.array(ref.astype(mx.float32))
    out_np = np.array(out.astype(mx.float32))
    diff = np.abs(ref_np - out_np)
    md = float(diff.max())
    if verbose:
        print(
            f"  T={total_len:>7} dtype={str(dtype):<12} ih={index_heads} "
            f"blocks={num_blocks} topk={topk_eff}  max|diff|={md:.3e}  "
            f"refnorm={float(np.abs(ref_np).max()):.3e}  {'OK' if md < 1e-2 else 'FAIL'}"
        )
    return md


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctxs", default="4096,32768")
    args = ap.parse_args()
    ctxs = [int(c) for c in args.ctxs.split(",")]

    print("MSA block-skip flash-decode kernel — parity vs gather+SDPA reference")
    worst = 0.0
    for ih in (4, 1):
        for dt in (mx.float32, mx.float16):
            for T in ctxs:
                for seed in range(3):
                    md = run(T, dt, ih, seed=seed, verbose=(seed == 0))
                    worst = max(worst, md)
    print(f"\nWORST max|diff| across all cases = {worst:.3e}  "
          f"({'PASS <1e-2' if worst < 1e-2 else 'FAIL'})")
