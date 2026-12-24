#!/usr/bin/env python3
"""
Offline standalone MOSS 4-step LoRA baker (zero runtime LoRA overhead on DSP).

Merges a Metheus MOSS LoRA directory (layers.{i}.proj.*.A.f16 / .B.f16, e.g.
moss_image_sft_4step_v2.0 or moss_bundle/turbo4) directly into a standalone copy
of a MOSS Q4 engine directory (weights_b0..41.f16).

Result:
  - Every block stays 63,700,992 bytes (60.75 MiB instead of 75.0 MiB with rank-128 LoRA)
  - 42/42 layers fit inside the 3000 MiB static DSP mapping budget (zero transient maps)
  - 8 MiB VTCM runs single-pass without LoRA scratch, eliminating 2x Q4 weight dequant
    and all runtime LoRA HMX products while preserving the exact 4-step model weights.
  - Original engine and LoRA directories are NEVER modified.

Usage:
  python tools/bake-moss-lora.py --engine <moss_bundle/engine> --lora <lora_dir> --out <output_engine_dir> [--strength 1.0]
"""
import argparse
import os
import shutil
import numpy as np

D = 3072
F = 8192
BLOCKS = 42
MATS = [
    ("proj.q", D, D, 1),
    ("proj.k", D, D, 1),
    ("proj.v", D, D, 1),
    ("proj.o", D, D, 1),
    ("proj.ffn_gate", D, F, 1),
    ("proj.ffn_up", D, F, 1),
    ("proj.ffn_down", F, D, 4),
]
EXPECTED_Q4_BYTES = 63700992


def q4_bytes(n: int) -> int:
    return n // 2 + n // 16


def unpack_q4_to_kn(raw: bytes, k_dim: int, n_dim: int) -> np.ndarray:
    """Unpack one Q4 HMX weight matrix [K x N] into float32 [N x K] (row = output n)."""
    n_elems = k_dim * n_dim
    n_blocks = n_elems // 1024
    packed = np.frombuffer(raw[: n_elems // 2], dtype=np.uint8).reshape(n_blocks, 4, 128)
    lo = (packed & 0x0F).astype(np.int16) - 8
    hi = (packed >> 4).astype(np.int16) - 8
    q = np.concatenate([lo, hi], axis=2).reshape(n_blocks, 1024)
    sc = np.frombuffer(raw[n_elems // 2 : q4_bytes(n_elems)], dtype=np.float16).astype(np.float32)
    sc = sc.reshape(n_blocks, 32)
    # In each 32x32 block: e = 32*(r&~1) + 2*c + (r&1) -> reshape (n_blocks, 16, 32, 2)
    q4d = q.reshape(n_blocks, 16, 32, 2).astype(np.float32)
    w_blk = q4d * sc[:, None, :, None]
    # Reconstruct [n_blocks, 32 (k_local), 32 (n_local)]
    w_kn = np.transpose(w_blk, (0, 1, 3, 2)).reshape(n_blocks, 32, 32)
    ng = n_dim // 64
    nb_k = k_dim // 32
    # Layout block index = (g*2 + half)*nb_k + kb -> [ng*2, nb_k, 32, 32] -> [N, K]
    w_4d = w_kn.reshape(ng * 2, nb_k, 32, 32)
    w_nk = np.transpose(w_4d, (0, 3, 1, 2)).reshape(n_dim, k_dim)
    return w_nk


def pack_kn_to_q4(w_nk: np.ndarray) -> bytes:
    """Pack float32 [N x K] into exact kengine.c quant_mat Q4 layout."""
    n_dim, k_dim = w_nk.shape
    ng = n_dim // 64
    nb_k = k_dim // 32
    n_blocks = ng * 2 * nb_k
    # [N, K] -> [ng*2, 32(n_local), nb_k, 32(k_local)] -> [n_blocks, 32(k), 32(n)]
    w_kn = np.transpose(w_nk.reshape(ng * 2, 32, nb_k, 32), (0, 2, 3, 1)).reshape(n_blocks, 32, 32)
    # Match kengine.c quant_mat: mx = signed element with maximum abs in each column c
    idx = np.argmax(np.abs(w_kn), axis=1)  # [n_blocks, 32]
    b_idx = np.arange(n_blocks)[:, None]
    c_idx = np.arange(32)[None, :]
    mx = w_kn[b_idx, idx, c_idx]
    dh_f16 = (mx / -8.0).astype(np.float16)
    dh = dh_f16.astype(np.float32)
    inv = np.where(dh != 0.0, 1.0 / dh, 0.0)
    v = w_kn * inv[:, None, :]
    u = np.clip(np.floor(v + 8.5), 0, 15).astype(np.uint8)
    # Reorder into HMX block order: [n_blocks, 16(r/2), 32(c), 2(r&1)] -> [n_blocks, 4, 2, 128]
    u_hmx = np.transpose(u.reshape(n_blocks, 16, 2, 32), (0, 1, 3, 2)).reshape(n_blocks, 4, 2, 128)
    packed = (u_hmx[:, :, 0, :] | (u_hmx[:, :, 1, :] << 4)).reshape(-1)
    return packed.tobytes() + dh_f16.reshape(-1).tobytes()


def load_lora_delta(lora_dir: str, block: int, name: str, k_dim: int, n_dim: int, strength: float):
    pa = os.path.join(lora_dir, f"layers.{block}.{name}.A.f16")
    pb = os.path.join(lora_dir, f"layers.{block}.{name}.B.f16")
    if not (os.path.isfile(pa) and os.path.isfile(pb)):
        return None
    a = np.fromfile(pa, dtype=np.float16)
    b = np.fromfile(pb, dtype=np.float16)
    rank = a.size // k_dim
    if rank <= 0 or a.size != rank * k_dim or b.size != n_dim * rank:
        raise ValueError(f"Unexpected LoRA shape for layers.{block}.{name}: A={a.size}, B={b.size}")
    a_f32 = a.reshape(rank, k_dim).astype(np.float32)
    b_f32 = b.reshape(n_dim, rank).astype(np.float32)
    return (b_f32 @ a_f32) * float(strength)


def bake_engine(engine_dir: str, lora_dir: str, out_dir: str, strength: float) -> None:
    if os.path.abspath(engine_dir) == os.path.abspath(out_dir):
        raise ValueError("--out must be a new standalone directory (never overwrite --engine)")
    fmt_path = os.path.join(engine_dir, "format.txt")
    if not os.path.isfile(fmt_path) or open(fmt_path, "r", encoding="ascii").read().strip() != "q4":
        raise ValueError("Source --engine must be a MOSS Q4 engine directory")
    os.makedirs(out_dir, exist_ok=True)
    for name in ("moss.txt", "format.txt", "moss_aux.f16", "moss_aux.json"):
        src = os.path.join(engine_dir, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(out_dir, name))
    for i in range(BLOCKS):
        p_src = os.path.join(engine_dir, f"params_b{i}.f32")
        if os.path.isfile(p_src):
            shutil.copy2(p_src, os.path.join(out_dir, f"params_b{i}.f32"))

    for i in range(BLOCKS):
        w_path = os.path.join(engine_dir, f"weights_b{i}.f16")
        with open(w_path, "rb") as fin:
            raw = fin.read()
        if len(raw) != EXPECTED_Q4_BYTES:
            raise ValueError(f"weights_b{i}.f16 size {len(raw)} != {EXPECTED_Q4_BYTES}")
        off = 0
        out_chunks = []
        touched = 0
        for name, k_dim, n_dim, splits in MATS:
            delta = load_lora_delta(lora_dir, i, name, k_dim, n_dim, strength)
            if delta is not None:
                touched += 1
            kq = k_dim // splits
            for q in range(splits):
                sz = q4_bytes(kq * n_dim)
                chunk = raw[off : off + sz]
                off += sz
                if delta is None:
                    out_chunks.append(chunk)
                else:
                    w_nk = unpack_q4_to_kn(chunk, kq, n_dim)
                    w_nk += delta[:, q * kq : (q + 1) * kq]
                    out_chunks.append(pack_kn_to_q4(w_nk))
        assert off == EXPECTED_Q4_BYTES
        merged = b"".join(out_chunks)
        assert len(merged) == EXPECTED_Q4_BYTES
        out_file = os.path.join(out_dir, f"weights_b{i}.f16")
        with open(out_file, "wb") as fout:
            fout.write(merged)
        print(f"block {i + 1:2d}/{BLOCKS}: merged {touched} LoRA matrices -> {len(merged) / (1024 * 1024):.2f} MiB")
    print(f"DONE: standalone baked Q4 MOSS engine written to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Bake a MOSS LoRA into a standalone Q4 engine copy")
    ap.add_argument("--engine", required=True, help="Source MOSS Q4 engine directory (read-only)")
    ap.add_argument("--lora", required=True, help="Metheus MOSS LoRA directory (layers.*.A.f16 / .B.f16)")
    ap.add_argument("--out", required=True, help="New standalone output engine directory")
    ap.add_argument("--strength", type=float, default=1.0, help="LoRA strength (default: 1.0)")
    args = ap.parse_args()
    bake_engine(args.engine, args.lora, args.out, args.strength)
