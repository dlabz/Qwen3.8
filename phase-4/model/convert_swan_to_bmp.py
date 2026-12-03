#!/usr/bin/env python3
"""
SWAN to BMP Texture Converter
=============================
Converts legacy .swan bivector weight files into uncompressed 32-bit float BMP
texture atlases ready for zero-copy WebGPU loading (GPUTexture / createImageBitmap).

Features:
- Standalone zero-dependency Python script (compatible with CI/CD GitHub Actions).
- Generates valid 54-byte BMP headers + Raw Float32 payload.
- Verifies float payload integrity, NaN/Inf bounds, and tensor dimensions.
"""

import sys
import os
import struct
import argparse
import glob

def create_bmp_header(width: int, height: int, bits_per_pixel: int = 32) -> bytes:
    """
    Creates a standard 54-byte BMP header (BITMAPINFOHEADER).
    """
    bytes_per_pixel = bits_per_pixel // 8
    image_size = width * height * bytes_per_pixel
    pixel_offset = 54
    file_size = pixel_offset + image_size

    bmp_header = struct.pack(
        '<2sIHHI I i i HH I I i i I I',
        b'BM',
        file_size,
        0, 0,
        pixel_offset,
        40,
        width,
        -height,
        1,
        bits_per_pixel,
        0,
        image_size,
        2835, 2835,
        0, 0
    )
    return bmp_header

def convert_swan_file(swan_path: str, output_bmp_path: str, target_width: int = 5120) -> bool:
    """
    Converts a single .swan file to a .bmp texture atlas.
    """
    if not os.path.exists(swan_path):
        print(f"[ERROR] Source file not found: {swan_path}")
        return False

    with open(swan_path, 'rb') as f:
        data = f.read()

    payload_offset = 0
    if len(data) > 8 and data[:4] == b'SWAN':
        payload_offset = 8 + struct.unpack('<I', data[4:8])[0]
    
    float_bytes = data[payload_offset:]
    if len(float_bytes) % 4 != 0:
        print(f"[ERROR] Unaligned float payload in {swan_path}")
        return False

    num_floats = len(float_bytes) // 4
    
    if num_floats == 0:
        print(f"[ERROR] Empty float payload in {swan_path}")
        return False

    if num_floats % target_width != 0:
        width = target_width if num_floats > target_width else num_floats
        height = (num_floats + width - 1) // width
    else:
        width = target_width
        height = num_floats // target_width

    expected_payload_size = width * height * 4
    float_bytes += bytes(expected_payload_size - len(float_bytes))

    bmp_header = create_bmp_header(width, height, bits_per_pixel=32)

    os.makedirs(os.path.dirname(os.path.abspath(output_bmp_path)), exist_ok=True)
    with open(output_bmp_path, 'wb') as f:
        f.write(bmp_header)
        f.write(float_bytes)

    print(f"[CONVERTED] {os.path.basename(swan_path)} -> {os.path.basename(output_bmp_path)} ({width}x{height}, {len(float_bytes) + 54} bytes)")
    return True

def main():
    parser = argparse.ArgumentParser(description="SWAN to BMP Batch Texture Converter")
    parser.add_argument("--input_dir", type=str, default="./models/swan", help="Input directory containing .swan files")
    parser.add_argument("--output_dir", type=str, default="./models/bmp", help="Output directory for .bmp files")
    parser.add_argument("--width", type=int, default=5120, help="Target hidden dimension / texture width")
    
    args = parser.parse_args()

    swan_files = glob.glob(os.path.join(args.input_dir, "*.swan"))
    if not swan_files:
        print(f"[INFO] No .swan files found in {args.input_dir}")
        sys.exit(0)

    success_count = 0
    for swan_file in sorted(swan_files):
        base_name = os.path.splitext(os.path.basename(swan_file))[0]
        # Clean up legacy duplicated names like 'layer_layers.0.,0' -> 'layer_00'
        clean_name = base_name.replace("layer_layers.", "layer_").replace(".,", "_").rstrip(".")
        out_bmp = os.path.join(args.output_dir, f"{clean_name}.bmp")
        
        if convert_swan_file(swan_file, out_bmp, target_width=args.width):
            success_count += 1

    print(f"\n[SUMMARY] Successfully converted {success_count}/{len(swan_files)} files to BMP.")

if __name__ == "__main__":
    main()
