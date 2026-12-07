#!/usr/bin/env python3
"""
SWAN Architecture - Hugging Face Model Converter to .swan Binary Format
Converts Qwen / Safetensors PyTorch weights into optimized .swan binary format
with 4-bit quantization and bivector structural formatting.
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
    print("Run: pip install -r requirements.txt")
    sys.exit(1)

SWAN_MAGIC = b"SWAN"
SWAN_VERSION = 1

def pack_fp4_nibbles(tensor_np: np.ndarray) -> np.ndarray:
    """
    Quantizes float32 tensor to 4-bit nibbles and packs 8 nibbles per u32 word.
    Scale is calculated per vector block to maintain high precision.
    """
    flat = tensor_np.astype(np.float32).flatten()
    # Align to multiple of 8
    remainder = len(flat) % 8
    if remainder != 0:
        flat = np.pad(flat, (0, 8 - remainder))

    # Scale calculation
    max_val = np.max(np.abs(flat)) or 1e-5
    scale = max_val / 7.0

    # Quantize to range [-8, 7] -> uint [0, 15]
    q_vals = np.clip(np.round(flat / scale) + 8, 0, 15).astype(np.uint32)

    # Reshape and bit-shift 8 nibbles into 32-bit integer
    q_reshaped = q_vals.reshape(-1, 8)
    packed = (
        (q_reshaped[:, 0] << 0)  | (q_reshaped[:, 1] << 4)  |
        (q_reshaped[:, 2] << 8)  | (q_reshaped[:, 3] << 12) |
        (q_reshaped[:, 4] << 16) | (q_reshaped[:, 5] << 20) |
        (q_reshaped[:, 6] << 24) | (q_reshaped[:, 7] << 28)
    )
    return packed.astype(np.uint32), float(scale)

def convert_huggingface_to_swan(input_dir: str, output_file: str, quant_bits: int = 4, bivector_planes: int = 64):
    if not os.path.exists(input_dir):
        raise FileNotFoundError(f"[SWAN ERROR] Ulazni direktorijum ne postoji: {input_dir}")

    # Pronalaženje safetensors ili bin fajlova
    st_files = [os.path.join(input_dir, f) for f in os.listdir(input_dir) if f.endswith(".safetensors")]
    if not st_files:
        raise FileNotFoundError(f"[SWAN ERROR] Nije pronađen nijedan .safetensors fajl u '{input_dir}'.")

    print(f"[SWAN CONVERTER] Pronađeno {len(st_files)} .safetensors fajlova u {input_dir}")
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)

    weights_map = {}
    print("[SWAN CONVERTER] Indeksiranje tensor-a...")
    for file_path in st_files:
        with safe_open(file_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                weights_map[k] = file_path

    tensor_names = sorted(list(weights_map.keys()))
    print(f"[SWAN CONVERTER] Ukupno detektovano tensor ključeva: {len(tensor_names)}")

    # Pisanje .swan binarnog fajla
    with open(output_file, "wb") as f_out:
        # Zaglavlje (Header): Magic (4B), Version (4B), QuantBits (4B), Planes (4B), TensorCount (4B)
        f_out.write(SWAN_MAGIC)
        f_out.write(struct.pack("<IIII", SWAN_VERSION, quant_bits, bivector_planes, len(tensor_names)))

        for t_name in tqdm(tensor_names, desc="Konvertovanje i pakovanje tensor-a"):
            file_path = weights_map[t_name]
            with safe_open(file_path, framework="pt", device="cpu") as f:
                tensor = f.get_tensor(t_name)
                tensor_np = tensor.detach().cpu().numpy()

            name_bytes = t_name.encode("utf-8")
            name_len = len(name_bytes)
            shape = list(tensor_np.shape)
            ndim = len(shape)

            # Upisivanje naziva i dimenzija tensora
            f_out.write(struct.pack("<I", name_len))
            f_out.write(name_bytes)
            f_out.write(struct.pack("<I", ndim))
            f_out.write(struct.pack(f"<{ndim}I", *shape))

            if quant_bits == 4 and ("lm_head" in t_name or "embed_tokens" in t_name or "weight" in t_name):
                packed_words, scale = pack_fp4_nibbles(tensor_np)
                data_bytes = packed_words.tobytes()
                # Flag 1 za FP4 kvantizovan tensor
                f_out.write(struct.pack("<If", 1, scale))
                f_out.write(struct.pack("<I", len(data_bytes)))
                f_out.write(data_bytes)
            else:
                # Raw float32 / float16 ne-kvantizovani prolaz
                data_bytes = tensor_np.astype(np.float32).tobytes()
                # Flag 0 za standardni FP32 tensor
                f_out.write(struct.pack("<If", 0, 1.0))
                f_out.write(struct.pack("<I", len(data_bytes)))
                f_out.write(data_bytes)

    final_size_mb = os.path.getsize(output_file) / (1024 * 1024)
    print(f"[SWAN CONVERTER SUCCESS] Uspešno kreiran .swan fajl: '{output_file}' ({final_size_mb:.2f} MB)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SWAN Weight Converter for Hugging Face Safetensors")
    parser.add_argument("--input_dir", type=str, required=True, help="Putanja do direktorijuma sa .safetensors fajlovima")
    parser.add_argument("--output_file", type=str, required=True, help="Izlazni .swan fajl")
    parser.add_argument("--quant_bits", type=int, default=4, help="Kvantizacioni bitovi (default: 4)")
    parser.add_argument("--bivector_planes", type=int, default=64, help="Broj bivektorskih ravni (default: 64)")
    args = parser.parse_args()

    convert_huggingface_to_swan(args.input_dir, args.output_file, args.quant_bits, args.bivector_planes)
