#!/usr/bin/env python3
"""
Merge a MOSS BF16 safetensors checkpoint + MOSS LoRA safetensors directly in FP32
and convert to a ready-to-use Metheus custom Q4 MOSS folder (zero double-quantization).
Uses Zig 0.17.0 to compile tools/moss_merge_q4.c (zero external Python dependencies).
"""
import argparse
import json
import os
import struct
import subprocess
import time
from pathlib import Path


def load_safetensors_header(path: Path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n).decode("utf-8"))
        data_start = 8 + n
    hdr.pop("__metadata__", None)
    return hdr, data_start


def read_f32_scalar(path: Path, data_start: int, entry: dict) -> float:
    o0, o1 = entry["data_offsets"]
    with open(path, "rb") as f:
        f.seek(data_start + o0)
        raw = f.read(o1 - o0)
    if entry["dtype"] == "F32":
        return struct.unpack("<f", raw[:4])[0]
    if entry["dtype"] == "F16":
        return struct.unpack("<e", raw[:2])[0]
    if entry["dtype"] == "BF16":
        u = struct.unpack("<H", raw[:2])[0] << 16
        return struct.unpack("<f", struct.pack("<I", u))[0]
    raise ValueError(f"Unsupported scalar dtype: {entry['dtype']}")


def main():
    ap = argparse.ArgumentParser(description="Merge MOSS BF16 + LoRA safetensors into Metheus Q4 folder")
    ap.add_argument("--base", required=True, help="Base MOSS BF16 .safetensors")
    ap.add_argument("--lora", required=True, help="MOSS LoRA .safetensors")
    ap.add_argument("--out", required=True, help="Output Metheus custom model directory")
    ap.add_argument("--strength", type=float, default=1.0, help="LoRA strength (default 1.0)")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    zig = root / "build/moss-tools/zig-x86_64-windows-0.17.0/zig.exe"
    c_src = root / "tools/moss_merge_q4.c"
    exe = root / "build/moss-v81/moss_merge_q4.exe"
    exe.parent.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["ZIG_GLOBAL_CACHE_DIR"] = str((root / "build/moss-v81/cache").resolve())
    print("Compiling native multithreaded merger/quantizer...")
    subprocess.run([str(zig), "cc", "-O3", str(c_src), "-o", str(exe)], check=True, env=env)

    base_path = Path(args.base).resolve()
    lora_path = Path(args.lora).resolve()
    out_root = Path(args.out).resolve()
    eng_dir = out_root / "engine"
    eng_dir.mkdir(parents=True, exist_ok=True)

    bh, bb = load_safetensors_header(base_path)
    lh, lb = load_safetensors_header(lora_path)

    # Detect base prefix (usually "model.diffusion_model.")
    prefix = "model.diffusion_model." if "model.diffusion_model.layers.0.proj.qkv.weight" in bh else ""
    lprefix = "diffusion_model." if "diffusion_model.layers.0.proj.q.lora_down.weight" in lh else ""

    # Write Metheus metadata files
    (out_root / "kind.txt").write_text("moss\n", encoding="ascii")
    (out_root / "defaults.txt").write_text(
        "sampler=uni_pc\nscheduler=normal\nshift=5.0\ncfg=1.0\nsteps=4\n", encoding="ascii"
    )
    (eng_dir / "moss.txt").write_text("moss\n", encoding="ascii")
    (eng_dir / "format.txt").write_text("q4\n", encoding="ascii")

    # Build moss_aux.json and manifest
    aux_keys = sorted(
        k for k in bh.keys()
        if not k.startswith(prefix + "layers.")
    )
    aux_tensors = {}
    aux_off = 0
    manifest_lines = [
        f"BASE {base_path}",
        f"LORA {lora_path}",
        f"OUTDIR {eng_dir}",
        f"STRENGTH {args.strength}",
    ]
    for k in aux_keys:
        e = bh[k]
        if e["dtype"] != "BF16":
            raise ValueError(f"Expected BF16 aux tensor {k}, got {e['dtype']}")
        name = k[len(prefix):] if prefix and k.startswith(prefix) else k
        elems = 1
        for d in e["shape"]:
            elems *= d
        aux_tensors[name] = {"shape": e["shape"], "offset": aux_off}
        manifest_lines.append(f"AUX {bb + e['data_offsets'][0]} {elems}")
        aux_off += elems * 2

    (eng_dir / "moss_aux.json").write_text(
        json.dumps({"tensors": aux_tensors}, indent=2) + "\n", encoding="utf-8"
    )

    # Params and blocks for all 42 layers
    for i in range(42):
        lp = f"{prefix}layers.{i}."
        n1 = bb + bh[lp + "norm1.weight"]["data_offsets"][0]
        n2 = bb + bh[lp + "norm2.weight"]["data_offsets"][0]
        qn = bb + bh[lp + "q_norm.weight"]["data_offsets"][0]
        kn = bb + bh[lp + "k_norm.weight"]["data_offsets"][0]
        manifest_lines.append(f"PARAMS {i} {n1} {n2} {qn} {kn}")

        o_qkv = bb + bh[lp + "proj.qkv.weight"]["data_offsets"][0]
        o_o = bb + bh[lp + "proj.o.weight"]["data_offsets"][0]
        o_ug = bb + bh[lp + "proj.ffn_up_gate.weight"]["data_offsets"][0]
        o_dn = bb + bh[lp + "proj.ffn_down.weight"]["data_offsets"][0]

        def lora_spec(mod: str):
            lk = f"{lprefix}layers.{i}.proj.{mod}"
            da = lh.get(lk + ".lora_down.weight")
            db = lh.get(lk + ".lora_up.weight")
            if not da or not db:
                return 0, 0.0, 0, 0
            if da["dtype"] != "F32" or db["dtype"] != "F32":
                raise ValueError(f"Expected F32 LoRA for {lk}")
            rank = da["shape"][0]
            al = lh.get(lk + ".alpha")
            alpha = read_f32_scalar(lora_path, lb, al) if al else float(rank)
            return rank, alpha / float(rank), lb + da["data_offsets"][0], lb + db["data_offsets"][0]

        specs = [lora_spec(m) for m in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")]
        parts = [f"BLOCK {i} {o_qkv} {o_o} {o_ug} {o_dn}"]
        for r, sc, oa, ob in specs:
            parts.append(f"{r} {sc:.9g} {oa} {ob}")
        manifest_lines.append(" ".join(parts))

    manifest = root / "build/moss-v81/merge_manifest.txt"
    manifest.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    t0 = time.time()
    print(f"Merging 42 blocks (BF16 + LoRA strength={args.strength}) -> Q4 in {out_root} ...")
    subprocess.run([str(exe), str(manifest)], check=True)
    dt = time.time() - t0
    print(f"COMPLETED in {dt:.1f}s -> {out_root}")


if __name__ == "__main__":
    main()
