#!/usr/bin/env python3
"""
SWAN Architecture - Hugging Face → .swan binary converter.
4-bit nibble packing + bivector header for Qwen / safetensors weights.
"""

import os
import sys
import struct
import argparse
import numpy as np

try:
    import torch
    from safetensors import safe_open
    from tqdm import tqdm
except ImportError as e:
    print(f"[SWAN CONVERTER ERROR] Missing dependency: {e}")
    print("Run: pip install torch safetensors numpy tqdm huggingface_hub")
    sys.exit(1)

SWAN_MAGIC = b"SWAN"
SWAN_VERSION = 1


def pack_fp4_nibbles(tensor_np: np.ndarray):
    """Quantize float32 → 4-bit nibbles, pack 8 nibbles per u32. Per-block scale."""
    flat = tensor_np.astype(np.float32).flatten()
    remainder = len(flat) % 8
    if remainder != 0:
        flat = np.pad(flat, (0, 8 - remainder))

    max_val = np.max(np.abs(flat)) or 1e-5
    scale = max_val / 7.0

    q_vals = np.clip(np.round(flat / scale) + 8, 0, 15).astype(np.uint32)
    q_reshaped = q_vals.reshape(-1, 8)
    packed = (
        (q_reshaped[:, 0] << 0)
        | (q_reshaped[:, 1] << 4)
        | (q_reshaped[:, 2] << 8)
        | (q_reshaped[:, 3] << 12)
        | (q_reshaped[:, 4] << 16)
        | (q_reshaped[:, 5] << 20)
        | (q_reshaped[:, 6] << 24)
        | (q_reshaped[:, 7] << 28)
    )
    return packed.astype(np.uint32), float(scale)


def convert_huggingface_to_swan(
    input_dir: str,
    output_file: str,
    quant_bits: int = 4,
    bivector_planes: int = 64,
):
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"[SWAN ERROR] Input dir does not exist: {input_dir}")

    st_files = sorted(
        os.path.join(input_dir, f)
        for f in os.listdir(input_dir)
        if f.endswith(".safetensors")
    )
    if not st_files:
        raise FileNotFoundError(
            f"[SWAN ERROR] No .safetensors files found in '{input_dir}'. "
            "Fetch step must write shards into this directory."
        )

    print(f"[SWAN CONVERTER] Found {len(st_files)} .safetensors file(s) in {input_dir}")
    os.makedirs(os.path.dirname(os.path.abspath(output_file)) or ".", exist_ok=True)

    weights_map = {}
    print("[SWAN CONVERTER] Indexing tensors…")
    for file_path in st_files:
        with safe_open(file_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                weights_map[k] = file_path

    tensor_names = sorted(weights_map.keys())
    print(f"[SWAN CONVERTER] Total tensors: {len(tensor_names)}")

    if len(tensor_names) == 0:
        raise RuntimeError("[SWAN ERROR] Zero tensors indexed — empty or corrupt shards?")

    with open(output_file, "wb") as f_out:
        # Header: Magic(4) Version(4) QuantBits(4) Planes(4) TensorCount(4)
        f_out.write(SWAN_MAGIC)
        f_out.write(
            struct.pack("<IIII", SWAN_VERSION, quant_bits, bivector_planes, len(tensor_names))
        )

        for t_name in tqdm(tensor_names, desc="Packing tensors"):
            file_path = weights_map[t_name]
            with safe_open(file_path, framework="pt", device="cpu") as f:
                tensor = f.get_tensor(t_name)
                tensor_np = tensor.detach().cpu().numpy()

            name_bytes = t_name.encode("utf-8")
            name_len = len(name_bytes)
            shape = list(tensor_np.shape)
            ndim = len(shape)

            f_out.write(struct.pack("<I", name_len))
            f_out.write(name_bytes)
            f_out.write(struct.pack("<I", ndim))
            f_out.write(struct.pack(f"<{ndim}I", *shape))

            quantize = quant_bits == 4 and (
                "lm_head" in t_name
                or "embed_tokens" in t_name
                or "weight" in t_name
            )

            if quantize:
                packed_words, scale = pack_fp4_nibbles(tensor_np)
                data_bytes = packed_words.tobytes()
                f_out.write(struct.pack("<If", 1, scale))  # flag=1 FP4
                f_out.write(struct.pack("<I", len(data_bytes)))
                f_out.write(data_bytes)
            else:
                data_bytes = tensor_np.astype(np.float32).tobytes()
                f_out.write(struct.pack("<If", 0, 1.0))  # flag=0 FP32
                f_out.write(struct.pack("<I", len(data_bytes)))
                f_out.write(data_bytes)

    final_size = os.path.getsize(output_file)
    print(
        f"[SWAN CONVERTER SUCCESS] {output_file} "
        f"({final_size / (1024*1024):.2f} MB, {len(tensor_names)} tensors)"
    )
    return final_size


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SWAN Weight Converter")
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--quant_bits", type=int, default=4)
    parser.add_argument("--bivector_planes", type=int, default=64)
    args = parser.parse_args()

    convert_huggingface_to_swan(
        args.input_dir, args.output_file, args.quant_bits, args.bivector_planes
    )
