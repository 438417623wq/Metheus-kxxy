#!/usr/bin/env python3
"""
Offline standalone Q8 -> Q4 repacker for MOSS QTE (Qwen3.5-9B) weights.
Creates an independent copy in a new directory (e.g. moss_bundle/qte_q4)
without modifying or overwriting the original moss_bundle/qte files.

Format layout (parity with engine/src/kengine.c wbytes/deq_mat):
  - Q8 (fmt=1): per 1024-element block -> 1024 int8 weights + 64 fp16 scales (1088 bytes)
    stored as [all N int8 weights][all N/16 fp16 scales] per matrix.
  - Q4 (fmt=2): per 1024-element block -> 512 packed nibbles (lo=even, hi=odd, signed [-8..7])
    + 64 fp16 scales (576 bytes), stored as [all N/2 packed bytes][all N/16 fp16 scales] per matrix.
"""
import argparse
import os
import shutil
import numpy as np

QD, QF, QL = 4096, 12288, 32
QIN_L = 12352
QIN_A = 10240


def q8_bytes(n: int) -> int:
    return n + n // 16


def repack_matrix_q8_to_q4(raw: memoryview, n: int) -> bytes:
    w_q8 = np.frombuffer(raw[:n], dtype=np.int8).reshape(-1, 32)
    sc_q8 = np.frombuffer(raw[n : n + n // 16], dtype=np.float16).reshape(-1, 1)
    fp = w_q8.astype(np.float32) * sc_q8.astype(np.float32)
    amax = np.max(np.abs(fp), axis=1, keepdims=True)
    sc_q4 = np.where(amax > 0.0, amax / 7.0, 0.0).astype(np.float16)
    inv = np.where(sc_q4.astype(np.float32) > 0.0, 1.0 / sc_q4.astype(np.float32), 0.0)
    q = np.clip(np.rint(fp * inv), -8, 7).astype(np.int8)
    u = (q & 0x0F).astype(np.uint8)
    packed = (u[:, 0::2] | (u[:, 1::2] << 4)).reshape(-1)
    return packed.tobytes() + sc_q4.reshape(-1).tobytes()


def convert_dir(src: str, dst: str) -> None:
    os.makedirs(dst, exist_ok=True)
    for name in ("qte.json", "qte_emb.bf16", "qte_norm.f32"):
        s = os.path.join(src, name)
        if os.path.isfile(s):
            shutil.copy2(s, os.path.join(dst, name))
    with open(os.path.join(dst, "format.txt"), "w", encoding="ascii") as f:
        f.write("q4\n")
    for i in range(QL):
        shutil.copy2(os.path.join(src, f"qte_l{i}.f32"), os.path.join(dst, f"qte_l{i}.f32"))
        lin = ((i + 1) % 4) != 0
        nin = QIN_L if lin else QIN_A
        qf4 = QD * (QF // 4)
        mats = [QD * nin, QD * QD, QD * QF, QD * QF, qf4, qf4, qf4, qf4]
        with open(os.path.join(src, f"qte_l{i}.w"), "rb") as fin:
            data = memoryview(fin.read())
        off = 0
        out_chunks = []
        for n in mats:
            sz = q8_bytes(n)
            out_chunks.append(repack_matrix_q8_to_q4(data[off : off + sz], n))
            off += sz
        assert off == len(data), f"layer {i} size mismatch: {off} vs {len(data)}"
        with open(os.path.join(dst, f"qte_l{i}.w"), "wb") as fout:
            for c in out_chunks:
                fout.write(c)
        print(f"layer {i + 1:2d}/{QL} -> {sum(len(c) for c in out_chunks) / (1024 * 1024):.1f} MiB")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Create standalone Q4 copy of MOSS QTE weights")
    p.add_argument("src", help="Path to original Q8 qte directory")
    p.add_argument("dst", help="Path to output standalone qte_q4 directory")
    args = p.parse_args()
    convert_dir(args.src, args.dst)
