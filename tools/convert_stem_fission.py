#!/usr/bin/env python3
"""Convert Meta Stem Fission checkpoints to a local stems.cpp GGUF (torch, numpy, gguf)."""

import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from gguf import GGUFWriter

import gguf_meta


REPO = "https://huggingface.co/facebook/stem-fission"
REVISION = "42d524af9997186360cc6a5dcc227c6100ac178a"
VARIANTS = {
    "v1-Small": ("stem_fission_v1_small", "medium", (
        ("encoder", "encoder-da2aaa09"), ("net.0", "separator-967e9642"),
    )),
    "v1-Large": ("stem_fission_v1_large", "highest", (
        ("encoder", "encoder-8045edcd"), ("net.0", "vocals-9b7b98a7"),
        ("net.1", "drums-d6cba0a7"), ("net.2", "bass-ebeedc44"),
    )),
    "dereverb-v1-Large": ("stem_fission_dereverb_v1_large", "highest", (
        ("encoder", "encoder-1b0c2502"), ("net.0", "separator-c089cc9b"),
    )),
}


def verified_checkpoint(path, expected):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if not digest.startswith(expected):
        raise ValueError(f"{path}: SHA-256 does not match upstream prefix {expected}")
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=VARIANTS, required=True)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="output GGUF file or existing directory")
    parser.add_argument("--quality", choices=("medium", "high", "highest"), help="default inference quality")
    parser.add_argument("--f32", action="store_true", help="store all weights in float32 (default: mixed F16/F32)")
    args = parser.parse_args()

    basename, quality, parts = VARIANTS[args.model]
    sources = ["vocals", "reverb"] if args.model.startswith("dereverb-") else ["vocals", "drums", "bass", "other"]
    files = []
    n_params = 0
    writer = GGUFWriter(None, "stem_fission", use_temp_file=True)
    writer.add_string("stems.model", basename)
    writer.add_array("stems.sources", sources)
    writer.add_uint32("stems.samplerate", 44100)
    writer.add_uint32("stems.audio_channels", 2)
    writer.add_string("stem_fission.variant", args.model)
    writer.add_string("stem_fission.quality", args.quality or quality)
    temp = None
    try:
        for prefix, part in parts:
            filename = f"stem-fission-{args.model}-{part}.pt"
            files.append(filename)
            print(f"Converting {filename}", flush=True)
            state = verified_checkpoint(args.weights_dir / filename, part.rsplit("-", 1)[1])
            for name, tensor in state.items():
                n_params += tensor.numel()
                half = not args.f32 and tensor.ndim >= 2 and name.endswith(".weight")
                value = tensor.to(torch.float16 if half else torch.float32).contiguous().numpy()
                if not np.isfinite(value).all():
                    raise ValueError(f"{filename}: {name} contains a non-finite converted value")
                writer.add_tensor(f"{prefix}.{name}", value)
            del state

        gguf_meta.add_general(writer, basename, n_params, "mit")
        gguf_meta.add_source(writer, args.model, "Meta", REPO, REVISION, files)
        out = args.out
        if out.is_dir():
            out /= gguf_meta.filename(basename, gguf_meta.size_label(n_params), "F32" if args.f32 else "F16")
        with NamedTemporaryFile(dir=out.parent, suffix=".gguf.part", delete=False) as f:
            temp = Path(f.name)
        writer.write_header_to_file(temp)
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        temp.replace(out)
        print(f"Wrote {out} ({n_params:,} parameters)")
    finally:
        writer.close()
        if temp is not None:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
