# stems.cpp

Stem separation for the gary ecosystem in C++ on [ggml](https://github.com/betweentwomidnights/ggml):
Meta's **HTDemucs v4** for 4 and 6 stems, and the **RoFormer** family (Mel-Band and Band-Split)
that UVR uses for vocals and instrumentals. **UVR DeNoise-Lite and DeNoise** use the VR 5.1
family for noise removal. No PyTorch, no Python at inference time.
A sibling of [sa3.cpp](https://github.com/betweentwomidnights/sa3.cpp) and
[audiocraft.cpp](https://github.com/betweentwomidnights/audiocraft.cpp): same ggml fork, same pin,
same build scripts, same service shape. It exists because gary4juce's Carey extract tab says
"if you have a stem separator it may work better". This is that separator.

The published HTDemucs and RoFormer models match their PyTorch references **sample for sample**. For HTDemucs that means
`demucs --shifts 0` on a 20 s song, through the whole split/overlap/trim path, at 71–126 dB SNR
per stem (float32 rounding). For the RoFormers it is the chunked `demix_track` the checkpoints
were published with, at 62–73 dB on CPU and CUDA:

| model | stems | params | F32 / F16 | Hugging Face |
|---|---|---|---|---|
| `htdemucs` | drums, bass, other, vocals | 42 M | 160 / 100 MiB | [thepatch/htdemucs-GGUF](https://huggingface.co/thepatch/htdemucs-GGUF) |
| `htdemucs_6s` | + guitar, piano | 27 M | 104 / 70 MiB | [thepatch/htdemucs-GGUF](https://huggingface.co/thepatch/htdemucs-GGUF) |
| `htdemucs_ft` | drums, bass, other, vocals (bag of 4 per-source fine-tunes, best quality, 4x the time) | 4x42 M | 640 / 400 MiB | [thepatch/htdemucs-GGUF](https://huggingface.co/thepatch/htdemucs-GGUF) |
| `mel_band_roformer_kim` | vocals, instrumental ([Kim's Mel-Band RoFormer](https://huggingface.co/KimberleyJSN/melbandroformer), MIT) | 228 M | 870 / 435 MiB | [thepatch/mel-band-roformer-kim-GGUF](https://huggingface.co/thepatch/mel-band-roformer-kim-GGUF) |
| `bs_roformer_viperx_317` | vocals, instrumental (viperx's BS-RoFormer ep_317; **no upstream license**, see its card) | 160 M | 609 MiB, F32 only | [thepatch/bs-roformer-viperx-317-GGUF](https://huggingface.co/thepatch/bs-roformer-viperx-317-GGUF) |

Files are named `<model>-<size>-v1.0-<F32|F16>.gguf`, e.g. `htdemucs-42M-v1.0-F32.gguf`.
[docs/DISTRIBUTION.md](docs/DISTRIBUTION.md) covers the naming, the repositories and the licenses.
F32 is the reference. F16 is published where it was measured to hold up (each model card has the
numbers).

The UVR VR denoise, de-echo and de-reverb models are published in F32 at
[thepatch/uvr-vr-GGUF](https://huggingface.co/thepatch/uvr-vr-GGUF) (**no upstream license**, see its
card): `./models.sh uvr_denoise uvr_deecho_normal` and so on. To convert them yourself instead:

| model | outputs | GGUF size | conversion |
|---|---|---|---|
| `uvr_denoise_lite` | noise, denoised | 16.8 MiB | `python tools/convert_vr.py --preset denoise_lite models/` |
| `uvr_denoise` | noise, denoised | 120.8 MiB | `python tools/convert_vr.py --preset denoise models/` |
| `uvr_deecho_normal` | no_echo, echo | 120.8 MiB | `python tools/convert_vr.py --preset deecho_normal models/` |
| `uvr_deecho_aggressive` | echo, no_echo | 120.8 MiB | `python tools/convert_vr.py --preset deecho_aggressive models/` |
| `uvr_deecho_dereverb` | no_reverb, reverb | 212.8 MiB | `python tools/convert_vr.py --preset deecho_dereverb models/` |

The converter downloads checksum-verified checkpoints and needs torch, numpy, scipy and gguf.
See [docs/VR.md](docs/VR.md)
for the supported VR family, the portable preprocessing contract and measured parity.

[anvuew's room dereverb](https://huggingface.co/anvuew/dereverb_room) (GPL-3.0) is a mono
BS-RoFormer for vocals recorded in a room: `bs_roformer_dereverb_room` (noreverb, reverb; 112.3 MiB
F32), published under GPL-3.0 at [thepatch/bs-roformer-dereverb-room-GGUF](https://huggingface.co/thepatch/bs-roformer-dereverb-room-GGUF)
(`./models.sh bs_roformer_dereverb_room`), or `python tools/convert_roformer.py --preset dereverb_room models/`.
A mono model runs on each channel of a stereo input separately, so its stems are stereo like
every other model's.

Two TFC-TDF models from UVR's and MSST's lists run on one more architecture (`tfc_tdf`). Both are
published in F32 with **no upstream license** (see their cards): `./models.sh mdx_net_kim_vocal_2
mdx23c_drumsep`. To convert them yourself instead (needs numpy and gguf, plus onnx for Kim or torch
and pyyaml for DrumSep):

| model | stems | GGUF size | conversion |
|---|---|---|---|
| `mdx_net_kim_vocal_2` | vocals, instrumental (UVR's MDX-Net Kim_Vocal_2) | 63.6 MiB | `python tools/convert_mdx.py --preset kim_vocal_2 models/` |
| `mdx23c_drumsep` | kick, snare, toms, hh, ride, crash (aufr33 & jarredou's MDX23C DrumSep, for a drum stem) | 417.3 MiB | `python tools/convert_mdx.py --preset drumsep models/` |

See [docs/MDX.md](docs/MDX.md) for the pinned sources, the chunking each one follows and parity.

Meta Stem Fission runs natively with local GGUFs converted from the official checkpoints.
See [Stem Fission conversion and validation](docs/STEM_FISSION.md) for the three variants,
their quality settings, and how to run them through the CLI, C ABI, or server.

See [docs/PARITY.md](docs/PARITY.md) for the numbers and how to reproduce them.

## Build

```bash
git clone --recurse-submodules https://github.com/betweentwomidnights/stems.cpp.git
cd stems.cpp
./build.sh cpu          # or: cuda | vulkan | metal | all   (windows: build.cmd cuda)
./models.sh             # htdemucs (F32); ./models.sh all, or name models; --encoding f16
```

`models.sh` (Windows: `models.cmd`) downloads from Hugging Face with curl. To convert the
checkpoints yourself instead (`pip install torch numpy pyyaml librosa gguf huggingface_hub demucs`):

```bash
python tools/convert_htdemucs.py htdemucs models/          # -> models/htdemucs-42M-v1.0-F32.gguf
python tools/convert_roformer.py --preset kim models/      # downloads Kim's checkpoint; --f16 for half the size
```

`build.sh` runs 4 compile jobs by default (`JOBS=8 ./build.sh cuda` to change it). An unbounded
`-j` on ggml's CUDA kernels used up 32 GB and took the build machine down.
Older nvcc with a newer gcc: `./build.sh cuda -DCMAKE_CUDA_HOST_COMPILER=g++-12`.

`ctest --test-dir build -C Release` runs the model-free tests: DSP round trips, the C ABI as a
host loads it, the `--version`/`--props` contract, and model-file resolution. The PyTorch parity
checks need references and are in [docs/PARITY.md](docs/PARITY.md).

Every pull request runs `ci/ggml-check.sh` (the `ggml check` workflow): a CPU build plus those
tests on Linux, macOS and Windows (MSVC), and a compile-only CUDA build. sa3.cpp, yuey.cpp, acestep.cpp and
audiocraft.cpp carry the same script, so a ggml submodule bump is built and tested here before it
merges, and the shared ggml fork can call the workflow with an unmerged revision (`ggml-ref`).

Prebuilt Windows runtimes (core, CUDA, Vulkan, standalone) are attached to each
[GitHub release](https://github.com/betweentwomidnights/stems.cpp/releases);
[docs/RUNTIME_RELEASE.md](docs/RUNTIME_RELEASE.md) covers the packages and how they are built.

## Run

```bash
stems-split -m models/htdemucs-42M-v1.0-F32.gguf -i song.wav -o stems/                     # 4 stems
stems-split -m models/htdemucs-42M-v1.0-F32.gguf -i loop.wav -o stems/ --two-stems drums   # drums + no_drums
stems-split -m models/htdemucs_6s-27M-v1.0-F32.gguf -i song.wav -o stems/ --stems guitar,piano
stems-split -m models/mel_band_roformer_kim-0.2B-v1.0-F32.gguf -i song.wav -o stems/       # vocals + instrumental
stems-split -m models/uvr_denoise_lite-4M-v1.0-F32.gguf -i recording.wav -o clean/ --stems denoised
stems-split -m models/uvr_denoise-32M-v1.0-F32.gguf -i recording.wav -o clean/ --stems denoised
stems-split -m models/uvr_deecho_normal-32M-v1.0-F32.gguf -i vocal.wav -o dry/ --stems no_echo
stems-split -m models/bs_roformer_dereverb_room-29M-v1.0-F32.gguf -i vocal.wav -o dry/ --stems noreverb
```

Any WAV works: 16/24/32-bit or float, any sample rate (band-limited resample to 44.1 kHz),
mono or stereo. Stems come out 16-bit, scaled down only if they would clip (demucs'
`--clip-mode rescale`), or `--float32`. `--shifts N` averages N random time shifts, like demucs,
at N times the cost. `--overlap` defaults to the model's own: 0.25 for HTDemucs, 0.5 for the
RoFormers (their `num_overlap: 2`).

VR models use cropped spectrogram windows instead; explicit `--overlap` and nonzero `--shifts`
are rejected. Both outputs reconstruct the model's filtered spectral representation, so their
sum is not guaranteed to reproduce the original waveform. VR does not add UVR's optional
aggressiveness, test-time augmentation, artifact merging or high-end mirroring.

`no_X` from `--two-stems X` is the **sum of the other stems**. That is demucs' definition, and it
is not the same as mix minus X. A single-stem RoFormer is the other way round: it estimates
vocals, and `instrumental` **is** the mix minus vocals, as in the inference script Kim's model
was published with.

## Service

```bash
stems-server --port 8010 --models-dir models
```

```
GET  /health
GET  /props                      version, ggml devices, the file each model name resolves to
GET  /api/models
POST /separate                   JSON in, {success, model, sample_rate, stems: {name: b64 wav}}
POST /api/juce/separate_audio    -> {success, session_id}
GET  /api/juce/poll_status/<id>  -> {status, progress, separation_in_progress, stems on completion}
```

Request: `audio_data` (base64 WAV) and optionally `model` (`htdemucs` | `htdemucs_6s` |
`htdemucs_ft` | `mel_band_roformer_kim` | `bs_roformer_viperx_317` | `uvr_denoise_lite` | `uvr_denoise` |
`uvr_deecho_normal` | `uvr_deecho_aggressive` | `uvr_deecho_dereverb` | `bs_roformer_dereverb_room` |
`mdx_net_kim_vocal_2` | `mdx23c_drumsep`),
`two_stems`, `stems` (list), `shifts`, `overlap`, `seed`, `float32`. The session
and poll shape is audiocraft.cpp's, so gary4juce can reuse the client code it already has for
terry. One job at a time. The model stays resident between requests and swaps when a different
one is asked for. `stems-server --version` and `--props` answer without binding a port or loading
a model; `STEMS_PORT`, `STEMS_HOST`, `STEMS_MODELS_DIR` and `STEMS_DEVICE` set the defaults.

## C ABI (libstems)

For embedding in a host (a JUCE/iPlug2 plugin, the iOS app, Tauri over FFI), the build also
produces `libstems.so` / `stems.dll` / `libstems.dylib`, or `libstems.a` with `-DSTEMS_STATIC=ON`
(forced on for iOS). The contract is `src/libstems_v1.h`. It is built the same way as sa3.cpp's
`libsa3_v1.h`: one exported symbol, `stems_get_api(STEMS_ABI_VERSION_1)`, returns a function
table. Structs are size-tagged (zero, set `size`, call the `*_init`, then fill in). The library
owns results and you free them with `result_free`. Progress and cancel are callbacks.

```c
const stems_api_v1* api = stems_get_api(STEMS_ABI_VERSION_1);
stems_context_config_v1 cfg = {sizeof cfg}; api->context_config_init(&cfg);
cfg.model_path = "models/htdemucs-42M-v1.0-F32.gguf";
stems_context* ctx; stems_error_v1 err = {sizeof err};
api->context_create(&cfg, &ctx, &err);

stems_request_v1 req = {sizeof req}; api->request_init(&req);
req.input.samples = buf; req.input.n_samples = n; req.input.n_channels = 2;
req.input.sample_rate = 48000; req.input.layout = STEMS_AUDIO_INTERLEAVED_V1;
stems_result_v1 res = {sizeof res}; api->result_init(&res);
api->separate(ctx, &req, &res, &err);   /* res.samples: [source][channel][sample] at 48 kHz */
api->result_free(&res);
api->context_destroy(ctx);
```

Input can be any rate, any channel count, planar or interleaved. Stems come back at the input's
sample rate and exact length, so a host never resamples. In a default build ggml is linked in
statically and kept private: `stems_get_api` is the only exported symbol, so a plugin can load
libstems next to libsa3 without their ggml copies colliding. The release packages instead ship
ggml and its backends as DLLs beside `stems.dll`, which loads its backends from its own folder;
see [docs/RUNTIME_RELEASE.md](docs/RUNTIME_RELEASE.md) for loading it from a plugin.
`tools/stems-libtest.c` is a complete example in plain C. Its output is byte-identical to
`stems-split --float32`.

## How it's put together

- `src/separator.h` is the interface every model architecture implements. `load_separator()` reads
  `general.architecture` from the GGUF and builds the matching one, so libstems, `stems-split` and
  `stems-server` never name a model class.
- `src/roformer.cpp` covers Mel-Band and BS-RoFormer in one class: band split, `depth` x (time
  transformer, freq transformer) with rotary attention, and a mask MLP per band, as one ggml graph
  per 8 s chunk. The two architectures differ only in which STFT bins form each band, and
  `tools/convert_roformer.py` writes that as plain index lists, so the runtime needs no librosa.
  Attention runs in groups of sequences so the score tensor stays under 256 MB.
- `src/tfc_tdf.cpp` runs TFC-TDF U-Nets (UVR's MDX-Net from its ONNX graph, MDX23C from its
  checkpoint) as one ggml graph per chunk, with UVR's or MSST's chunking as the GGUF says.
- `src/htdemucs.cpp` holds the network as one ggml graph per 7.8 s segment: freq branch, time branch,
  and the 5-layer cross-transformer between them. Every conv is an F32 im2col plus matmul. Transposed convs
  are a matmul plus an explicit overlap-add, so only ops every backend has are used.
- `src/stft.h`: torch's `stft`/`istft` as HTDemucs calls them, on the host in double precision.
- `HTDemucs::separate` reproduces `demucs.apply.apply_model` (bag → shifts → split → segment),
  including the detail that the last segment is centre-padded with real audio from before it,
  not with silence.
- `tools/convert_htdemucs.py` converts the official checkpoints to GGUF. It needs `demucs` at
  conversion time only. `tools/dump_refs.py` and `stems-parity` are the parity harness.

## Authors

stems.cpp was written by [tinycrops](https://github.com/tinycrops), who did the port, the parity work
and the C ABI. It is maintained by betweentwomidnights alongside sa3.cpp, audiocraft.cpp and yuey.cpp
on the same ggml fork. tinycrops' original repo is at
[github.com/tinycrops/stems.cpp](https://github.com/tinycrops/stems.cpp).

## Credits

[Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui) for the VR 5.1
network and preprocessing configurations (see [docs/VR.md](docs/VR.md) for pinned sources),
[demucs](https://github.com/facebookresearch/demucs) (Défossez et al., MIT, code and weights),
[ggml](https://github.com/ggml-org/ggml). The GGUF loader, WAV reader, HTTP session helpers
and build scripts come from betweentwomidnights' audiocraft.cpp and sa3.cpp (MIT).
