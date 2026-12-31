#!/usr/bin/env python3
"""Compare stems-split with Meta's reference on generated stereo audio.

The environment needs the upstream stem_fission package and torch/torchaudio.
The native CLI and reference run serially so each GPU peak stands on its own.
"""

import argparse
from functools import partial
import math
from pathlib import Path
import subprocess
from threading import Event, Thread
from time import perf_counter

import torch
from stem_fission import MODELS, StemSeparator, load_audio, save_wav


RATE = 44100


def fixture(seconds, wet_voice=False):
    n = round(RATE * seconds)
    t = torch.arange(n) / RATE
    phase = 2 * math.pi * (175 * t + 1.1 * torch.sin(2 * math.pi * 3 * t))
    harmonic = sum(torch.sin(i * phase + 0.2 * i) / i for i in range(1, 9))
    harmonic = harmonic * torch.sin(2 * math.pi * 0.9 * t).square() * 0.13
    if wet_voice:
        # Keep a direct pitched source and add different room reflections to each channel.
        stereo = torch.stack((harmonic, .9 * harmonic))
        for delay, gain_l, gain_r in ((.019, .35, .11), (.032, .16, .32), (.057, -.21, -.14),
                                       (.094, .14, .19), (.154, -.08, .09), (.222, .05, -.06)):
            samples = round(delay * RATE)
            if samples < n:
                stereo[0, samples:] += gain_l * harmonic[:-samples]
                stereo[1, samples:] += gain_r * harmonic[:-samples]
        return stereo
    low = torch.sin(2 * math.pi * 69 * t) * torch.exp(-2.2 * torch.remainder(t, 0.48)) * 0.18
    hit = torch.randn(n, generator=torch.Generator().manual_seed(283))
    hit = hit * torch.exp(-90 * torch.remainder(t, 0.24)) * 0.12
    texture = 0.045 * torch.sin(2 * math.pi * (600 * t + 40 * t.square()))
    return torch.stack((0.84 * harmonic + low + hit + texture,
                        harmonic + 0.9 * low + 0.72 * hit.roll(13) - 0.8 * texture))


class Vram:
    def __init__(self, device):
        self.stop = Event()
        self.values = []
        self.device = device

    def sample(self):
        try:
            value = subprocess.check_output(["nvidia-smi", "-i", self.device, "--query-gpu=memory.used",
                                             "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL,
                                            timeout=5)
            self.values.append(int(value.strip()))
        except (OSError, subprocess.SubprocessError, ValueError):
            pass

    def poll(self):
        while not self.stop.wait(0.1):
            self.sample()

    def __enter__(self):
        self.sample()
        self.thread = Thread(target=self.poll)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()
        if self.values:
            print(f"Device VRAM baseline/peak: {self.values[0]}/{max(self.values)} MiB", flush=True)


def tile_reference(model, size):
    """Run the same PyTorch modules on smaller groups of independent sequences."""
    def forward(original, axis, tokens, *args):
        if tokens.shape[axis] <= size:
            return original(tokens, *args)
        return torch.cat([original(tile, *args) for tile in tokens.split(size, dim=axis)], dim=axis)

    for separator in model.separators.values():
        for layer in separator.layers:
            for block in (layer.time, layer.band):
                block.forward = partial(forward, block.forward, 0)
        for module in (separator.encoder.attention, separator.decoder.attention):
            module.forward = partial(forward, module.forward, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--quality", choices=("medium", "high", "highest"))
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=4.5)
    parser.add_argument("--input", type=Path, help="use a local stereo 44.1 kHz WAV instead of the generated fixture")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--gpu-index", default="0", help="nvidia-smi device index to sample")
    parser.add_argument("--reference-dtype", choices=("float32", "bfloat16"))
    parser.add_argument("--reference-tile", type=int, default=0,
                        help="group independent sequences in the PyTorch reference to bound its FP32 memory")
    parser.add_argument("--skip-reference", action="store_true", help="reuse reference WAVs in --work")
    parser.add_argument("--skip-native", action="store_true", help="reuse native WAVs in --work")
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--min-snr", type=float, help="minimum SNR in dB for stems above 1%% of mixture RMS")
    parser.add_argument("--max-mix-error-db", type=float, help="fail if a stem's error exceeds this dB relative to the mix RMS")
    args = parser.parse_args()
    if not (args.reference_only or args.skip_native) and (not args.gguf or not args.split):
        parser.error("--gguf and --split are required for native inference")
    if args.skip_reference and args.reference_only:
        parser.error("--skip-reference and --reference-only are mutually exclusive")
    if args.reference_tile < 0:
        parser.error("--reference-tile must be nonnegative")

    spec = MODELS[args.model]
    missing = [f for f in (spec.encoder_weights, *spec.separator_weights.values()) if not (args.weights_dir / f).is_file()]
    if missing and not args.skip_reference:
        parser.error(f"local upstream checkpoints missing: {', '.join(missing)}")

    args.work.mkdir(parents=True, exist_ok=True)
    if args.input:
        audio, rate = load_audio(args.input)
        if rate != RATE or audio.ndim != 2 or audio.shape[0] != 2:
            parser.error("--input must be stereo at 44.1 kHz")
    else:
        if not math.isfinite(args.seconds) or args.seconds < 1 / RATE:
            parser.error("--seconds must describe at least one sample")
        audio = fixture(args.seconds, wet_voice=args.model.startswith("dereverb-"))

    if not torch.isfinite(audio).all():
        parser.error("input samples must be finite")
    # Match stems-split's WAV reader before either implementation sees the input.
    # Float WAVs decoded from MP3 can contain samples outside full scale.
    clipped = int((audio.abs() > 1).sum())
    if clipped:
        print(f"Clamped {clipped} input samples to the CLI's [-1, 1] range", flush=True)
        audio = audio.clamp(-1, 1)
    source = args.work / "fixture.wav"
    save_wav(source, audio, RATE)
    reference = args.work / "reference"
    native = args.work / "native"
    if args.skip_reference and any(not (reference / f"{stem}.wav").is_file() for stem in spec.stems):
        parser.error("--skip-reference requires reference WAVs for every stem in --work")
    if args.skip_native and any(not (native / f"{stem}.wav").is_file() for stem in spec.stems):
        parser.error("--skip-native requires native WAVs for every stem in --work")
    if not (args.reference_only or args.skip_native):
        native.mkdir(exist_ok=True)
        print("Native stems-split", flush=True)
        with Vram(args.gpu_index):
            subprocess.run([str(args.split.resolve()), "--model", str(args.gguf), "--input", str(source),
                            "--out", str(native), "--device", "gpu" if args.device == "cuda" else "cpu", "--float32"],
                           check=True)

    if not args.skip_reference:
        print(f"Meta reference on {args.device}", flush=True)
        reference.mkdir(exist_ok=True)
        dtype = getattr(torch, args.reference_dtype) if args.reference_dtype else None
        with Vram(args.gpu_index):
            model = StemSeparator.from_pretrained(args.model, quality=args.quality, device=args.device,
                                                   dtype=dtype, weights_dir=args.weights_dir)
            if args.reference_tile:
                tile_reference(model, args.reference_tile)
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            stems = model.separate(audio, RATE)
            if args.device == "cuda":
                torch.cuda.synchronize()
                print(f"PyTorch allocated peak: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
            print(f"Reference inference: {perf_counter() - start:.3f} s", flush=True)
        for stem, wave in stems.items():
            save_wav(reference / f"{stem}.wav", wave, RATE)

    if args.reference_only:
        return
    output = []
    mix_rms = audio.double().square().mean().sqrt().item()
    for stem in spec.stems:
        a, sr_a = load_audio(native / f"{stem}.wav")
        b, sr_b = load_audio(reference / f"{stem}.wav")
        assert sr_a == sr_b == RATE and a.shape == b.shape == audio.shape, stem
        assert torch.isfinite(a).all() and torch.isfinite(b).all(), stem
        err = a.double() - b.double()
        rms = b.double().square().mean().sqrt().item()
        err_rms = max(err.square().mean().sqrt().item(), 1e-12)
        snr = 20 * math.log10(max(rms, 1e-12) / err_rms)
        mix_err = 20 * math.log10(err_rms / max(mix_rms, 1e-12))
        cosine = torch.nn.functional.cosine_similarity(a.double().flatten(), b.double().flatten(), dim=0).item()
        print(f"{stem:>6}: ref RMS {rms:.6f}, SNR {snr:6.2f} dB, error vs mix {mix_err:7.2f} dB, "
              f"cosine {cosine:.6f}, max error {err.abs().max():.6f}")
        if args.min_snr is not None and rms > max(1e-10, 0.01 * mix_rms):
            assert snr >= args.min_snr, stem
        if args.max_mix_error_db is not None:
            assert mix_err <= args.max_mix_error_db, stem
        output.append(a)
    if spec.residual:
        torch.testing.assert_close(sum(output), audio, rtol=0, atol=2e-6)


if __name__ == "__main__":
    main()
