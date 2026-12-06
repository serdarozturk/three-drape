"""Convert a NeDO PyTorch checkpoint (.pt) into the flat binary three-drape loads.

Usage: python tools/convert_checkpoint.py path/to/checkpoint.pt public/nedo-weights.bin

Layout: b"NEDO" | u32 json_length | json (padded with spaces to 4 bytes) | float32 little-endian data.
The json holds {"config": {...}, "tensors": {name: {"shape": [...], "offset": <float index>}}}.
"""
import json
import struct
import sys

import numpy as np
import torch


def main(source, target):
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    tensors, chunks, offset = {}, [], 0
    for name, value in checkpoint["network"].items():
        data = value.detach().float().numpy().astype("<f4").ravel()
        tensors[name] = {"shape": list(value.shape), "offset": offset}
        chunks.append(data)
        offset += data.size
    header = json.dumps({"config": checkpoint["config"]["network"], "tensors": tensors}).encode()
    header += b" " * (-len(header) % 4)
    with open(target, "wb") as handle:
        handle.write(b"NEDO" + struct.pack("<I", len(header)) + header + np.concatenate(chunks).tobytes())
    print(f"wrote {target}: {offset} floats, {len(tensors)} tensors")
    for name, info in tensors.items():
        print(f"  {name}: {info['shape']}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
