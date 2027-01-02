# Meta Stem Fission

| Upstream variant | stems.cpp model ID | Stems in output order | Mixed F16 size |
| --- | --- | --- | ---: |
| `v1-Small` | `stem_fission_v1_small` | vocals, drums, bass, other | 891 MB |
| `v1-Large` | `stem_fission_v1_large` | vocals, drums, bass, other | 2,099 MB |
| `dereverb-v1-Large` | `stem_fission_dereverb_v1_large` | vocals, reverb | 1,837 MB |

The implementation follows Meta's [reference source at `5f4ab8b`](https://github.com/facebookresearch/stem-fission/tree/5f4ab8b5a12427bba01634497e80f1692f2d6693).
Meta's [code](licenses/stem-fission.txt), [checkpoints](https://huggingface.co/facebook/stem-fission/tree/42d524af9997186360cc6a5dcc227c6100ac178a),
and the [PupuM2D encoder weights](licenses/pupum2d.txt) are MIT licensed.

## Convert and run

Use Python 3.11 or newer with `torch`, `numpy` and `gguf`. Download the official `.pt` files
for the chosen variant into a local folder. The converter checks each file against the SHA-256
prefix from Meta's checkpoint manifest. For example, with the Hugging Face CLI installed:

```sh
mkdir -p models
hf download facebook/stem-fission --revision 42d524af9997186360cc6a5dcc227c6100ac178a --include 'stem-fission-v1-Small-*.pt' --local-dir weights
python tools/convert_stem_fission.py --model v1-Small --weights-dir weights --out models/
stems-split --model models/stem_fission_v1_small-0.4B-v1.0-F16.gguf --input mix.wav --out stems --float32
```

`--out` accepts a filename or an existing directory. The default stores linear and convolution
weights in F16 and retains the other weights in F32. `--f32` preserves full checkpoint weight
precision. Inference uses the existing ggml runtime. The C ABI opens the same GGUF directly.
The server finds it by model ID when its canonical filename is in `--models-dir`.

`--quality` on the converter records the default pass count and overlap in the GGUF. `medium`
uses half-chunk hops and a single pass. `high` uses the same hops and three passes for Large.
`highest` uses quarter-chunk hops and three passes for Large. Small defaults to `medium`, and
the other variants default to `highest`. The existing runtime `overlap` option overrides the hop.

The model operates on stereo at 44.1 kHz with eight-second chunks. Small predicts four stems
jointly. Large refines three separate estimates using one shared audio encoder. Large's `other`
and dereverb's `reverb` are mixture residuals at the model sample rate. The existing CLI,
library and server handle channel conversion and sample-rate conversion around the model.

The spectral stages tile over frames with convolution halos. The axial stages tile over
independent bands or frames and keep the full attention sequence. The stages reuse ggml workspace
and keep their intermediate tokens and encoder features on the inference backend.

## Compare with upstream

Install Meta's reference package from the pinned source in a test environment with CUDA
PyTorch. Run the parity harness with the same quality as the GGUF. It generates deterministic
stereo test audio, compares each output WAV, and samples device-wide memory with `nvidia-smi`.

```sh
python tests/stem_fission_parity.py --model v1-Small --seconds 4.5 \
  --weights-dir weights --gguf models/stem_fission_v1_small-0.4B-v1.0-F16.gguf \
  --split build-cuda/bin/stems-split --work build-cuda/stem-fission-parity
```

`--input` accepts an existing stereo 44.1 kHz WAV for validation. `--reference-dtype float32`
selects FP32 PyTorch, and `--reference-tile 32` limits the number of independent sequences it
evaluates at once when the full FP32 activations exceed GPU memory. Use `--min-snr` for a
per-stem comparison or `--max-mix-error-db` to bound the discrepancy relative to the mixture.
The harness applies the CLI's input clamp to both sides so a float WAV decoded from MP3
can be used for sample-aligned comparisons.

## Vulkan profiling

Build with `-DSTEMS_VULKAN=ON` and select the target GPU with `STEMS_GPU` when more than
one is present. Compare warm `stems-split` runs with the same GGUF, input and quality.
Keep a separate run for per-operation GPU timings. On PowerShell, set
`$env:GGML_VK_PERF_LOGGER = '1'` and `$env:GGML_VK_PERF_LOGGER_FREQUENCY = '100000'`
to print the aggregate profile when the backend shuts down. Remove these variables
for end-to-end measurements because profiling adds synchronization.

On a six-second Small test excerpt on the RTX 5070, the original Vulkan profile spent
33% of recorded GPU time in matrix multiplications, 30% in adds and copies, and 5% in
flash attention. Grouping tile submissions, applying conditioning before each band tile
is written, and using the smallest supported spectral head width reduced warm inference
from about 5.0 s to 4.4 s with identical WAVs on that fixture. These graph changes use
shared ggml operations. Metal performance still needs measurement on Apple hardware.
On a separate two-second Large run, sampled device memory peaked at 3,596 MiB before
and 3,794 MiB after the changes. The two Large runs also produced identical WAVs.

On a six-second Large excerpt at `highest`, the four common axial feed-forward GEMM
shapes accounted for about 13.9 s of recorded GPU time. The packed axial attention
graph rotates Q and K together and casts the K/V views directly into the attention
layout. It reduced contiguous copies from 85,251 to 17,859. Combined `CONT` and `CPY`
GPU time fell from 8.27 s to 4.52 s on the RTX 5070 Laptop GPU. The four WAVs were
byte-identical to the baseline. Against Meta BF16, per-stem SNR ranged from 28.09 to
37.41 dB, with bass at 37.41 dB. Device-wide VRAM peaked at 4,308 MiB before and
3,897 MiB after in one pair sampled every 500 ms. The graph uses shared ggml
operations and checks backend support before using the strided inputs.

| Large inference on the same excerpt | Baseline | Packed attention |
| --- | ---: | ---: |
| Profiling and VRAM sampling off, first pair | 138.85 s | 133.57 s |
| Profiling and VRAM sampling off, repeat | 150.10 s | 142.67 s |
| VRAM sampled, reverse run order | 143.31 s | 157.37 s |

### Axial feed-forward Vulkan kernel experiment

The shared ggml experiment specializes the cooperative-matrix kernel for the
broadcast-weight down projection at `M=512`, `N=256`, `K=2048`, and `batch=32`.
Its tile is 128 output channels by 64 tokens, with 64 K elements per step and
128 invocations. The batch already fills the GPU with output tiles, so one
workgroup can finish each tile and store the F32 result directly. This changes
the grouping of the F16 partial sums from the original split-K path. Enable the
experiment with `GGML_VK_ENABLE_F16_BATCH_MATMUL=1` in a build of ggml review
commit `4678a3a2` on `feature/vulkan-batched-f16-matmul`.

The matched profiles of the six-second Large `highest` excerpt on the RTX 5070
Laptop GPU recorded 1.103 ms per call for that shape before and 0.754 ms after.
Across 5,400 calls, its GPU time went from 5.96 s to 4.07 s. The 801-token
projection had comparable timings in both profiles. The tuning is scoped to
the 256-token shape. With profiling off, the final build took 151.39 s with
tuning disabled and 151.33 s with it enabled. That pair measured a kernel gain
and essentially equal end-to-end inference times. The earlier trial that also
tuned the 801-token cases took 163.74 s before and 180.04 s after.

The final tuned WAVs scored 45.75–65.43 dB SNR against the original Vulkan WAVs
and 28.56–37.22 dB against Meta BF16. The parity harness passed the 23 dB
per-stem SNR floor, the −32 dB mixture-relative error limit, and the mixture
residual check. Explicit F32 accumulation produced the same values across the
isolated projection shapes with the tuning flag off and on.

For a Metal port, build with `-DSTEMS_METAL=ON` and use the same ggml `MUL_MAT`
graph with broadcast F16 weights and F32 activations. Profile the matrix-multiply
dispatch in `ggml-metal-ops.cpp` for `M=512`, `K=2048`, `N=256/801`, and batch
sizes `32/10/6`. Tune Metal's threadgroup tiles using its own occupancy and
preserve its accumulation contract. Use the original Metal path and the cached
Meta BF16 output as parity references on the same clip. Apple hardware is
needed to verify the port.

### Projection bias and residual writeback

With GPU timestamp logging off, the six-second Large `highest` stage profile took
167.73 s. The two axial stages totaled 112.50 s, the spectral encoder and decoder
18.59 s, and the shared audio encoder 6.74 s. STFT, spectral packing, masking and
inverse STFT totaled 6.62 s. The stage timers produced the same four WAVs as the
ordinary build.

Within those stages, 3,708 graph evaluations spent 17.40 s recording and submitting
commands and 123.13 s in backend synchronization, including waits for GPU work.
Graph support checks and workspace allocation took 0.32 s.
The separate GPU timestamp run recorded 22.92 s in matrix multiplies, 10.32 s in
adds, 5.51 s in GELU, 5.00 s in fused RMS normalization and multiplication, and
4.15 s in flash attention. These measurements use separate timing runs and the
backend timings are nested within the stage timings.

The model expresses the writeback as `MUL_MAT → ADD(channel bias) → ADD(residual)`
with F32 adds in that order. The Vulkan experiment recognizes that graph pattern
and performs the adds in the cooperative-matrix store or the split-K reduction.
Enable it with `GGML_VK_ENABLE_MATMUL_BIAS_RESIDUAL=1` in a build of ggml review
commit `1a56a5a2` on `feature/vulkan-matmul-bias-residual`.

On the same excerpt with one window for GPU profiling, 3,672 projection fusions
replaced 7,344 standalone adds. The number of standalone `ADD` dispatches fell
from 22,910 to 15,566, and all four WAVs matched byte for byte. Isolated trials
of the two main projection chains also matched exactly with fusion enabled and
took 10–26% less time across two runs.

| Full excerpt, GPU timestamp logging off | Baseline | Fusion |
| --- | ---: | ---: |
| Fusion ran first | 152.94 s | 159.91 s |
| Baseline ran first | 158.83 s | 156.65 s |

The full-clip timings varied in both directions. Each run produced four
byte-identical WAVs against the original Vulkan outputs, and the Meta BF16 parity
checks passed at 28.09–37.41 dB per stem. The isolated tests also matched with
forced Stream-K and when explicitly requesting F32 accumulation.

For Metal, the same pattern can feed the full matrix-matrix store in
`kernels/mul_mm.metal` and `kernels/mul_mm_tensor.metal`. The existing few-row
MMA residual fusion shows how the Metal matcher hands off the residual, while
the axial projections use 256 or 801 tokens. The full matrix-matrix store needs
both the broadcast bias and the matching residual tile. Validate the two adds
in order and compare with the same clip and Meta reference on Apple hardware.

### Axial graph waits

A full six-second Large `highest` run on the RTX 5070 Laptop GPU used 3,708
graph evaluations and took 163.03 s with host and GPU timestamps enabled.
The graph evaluations accounted for 138.30 s. Vulkan recorded 57.80 s inside
compute command-buffer intervals after merging overlaps, and 69.61 s from each
graph's first GPU timestamp to its last. Host calls to prepare and submit the
command buffers and fence markers took 0.71 s. The GPU intervals include device
stalls and can overlap host recording. The profiler added two timestamps per
command buffer and read them after the existing completion fence.

The first graph of each axial pass accounted for 55.25 s outside the GPU
envelopes. Its median outside time was 125.55 ms, compared with about 0.4 ms for
the following graphs in the pass. Grouping a whole pass in the same graph
reduced one-window evaluations from 1,236 to 372. The grouped graph preserved
the exact attention sequences and tile shapes, and the four WAVs matched byte
for byte.

Larger groups alone took roughly 50 s on the single-window test. Reusing the
two axial activation buffers took 30.45 s with four tiles per graph and 29.65 s
with the whole pass grouped. With four-tile groups, the axial time between
first submit and fence completion that fell outside the GPU envelopes dropped
from 19.74 s to 1.53 s on that window when the activation buffers were reused.

With both changes, the full profiled run took 106.84 s across 1,116 graph
evaluations. Vulkan recorded 7,618 compute command buffers, down from 35,968,
and axial graph time outside the GPU envelopes fell from 56.36 s to 4.35 s.
The ggml graph allocator's workspace was 402.1 MiB in both runs. With the
profilers off, the new build took 108.72 s. Baseline runs took 229.44 s and
174.02 s. All full-clip WAVs matched the original Vulkan outputs byte for byte
and passed the Meta BF16 parity checks at 28.09–37.41 dB SNR per stem.

Allocation reuse and graph grouping use shared ggml APIs. Mixed-precision GPU
runs group up to 32 axial tiles. Each axis completes before the next reuses its
input buffer. Metal uses the same model path. Its timing and parity are pending
an Apple run.

## MSI measurements

Windows 11, RTX 5070 Laptop GPU with 8 GB, CUDA 12.8, PyTorch 2.11. Native timings are
`stems-split` inference after loading the GGUF. The reference timings start after loading its
checkpoints. Peak MiB are device-wide samples, including the runtime and driver allocations.

| Variant and fixture | Native encoding | Native time / peak | Meta dtype | Meta time / peak |
| --- | --- | ---: | --- | ---: |
| Small `medium`, 4.50 s | mixed F16 | 8.94 s / 1,998 MiB | BF16 | 17.29 s / 3,684 MiB |
| Small `medium`, 4.50 s | mixed F16 | 7.22 s / 1,998 MiB | FP32 | 19.73 s / 7,134 MiB |
| Small `medium`, 4.50 s | F32 | 14.27 s / 2,758 MiB | FP32 | 19.73 s / 7,134 MiB |
| Large `highest`, 1.25 s | mixed F16 | 34.49 s / 3,504 MiB | BF16 | 30.01 s / 7,820 MiB |
| Large `highest`, 1.25 s | F32 | 103.80 s / 5,370 MiB | FP32, tiled | 57.67 s / 6,790 MiB |
| Dereverb `highest`, 1.25 s with synthetic room reflections | mixed F16 | 8.93 s / 3,216 MiB | BF16 | 17.81 s / 7,558 MiB |

Small's mixed F16 outputs scored 35.8–64.6 dB SNR per stem against Meta FP32. Its F32
outputs scored 59.9–81.8 dB. The comparison with Meta BF16 scored 22.3–51.8 dB on Small
and 34.5–50.6 dB on dereverb. Large's signal was assigned almost entirely to `other`.
In the BF16 comparison, `other` scored 45.6 dB SNR. Error RMS for the three near-silent
stems was at least 46 dB below mixture RMS, with per-stem SNR from −0.8 to 2.6 dB. In the
FP32 comparison, `other` scored 74.5 dB SNR. Error RMS for the three quiet stems was at
least 79 dB below mixture RMS, with per-stem SNR from 8.8 to 26.8 dB.

The untiled Large FP32 reference saturated device VRAM on this MSI and was stopped. Its
tiled comparison uses the same model with groups of 32 independent sequences. The runs
measure numerical agreement on synthetic signals. Listening quality on complete songs
and inference on other GPU backends remain unmeasured.

The existing F32 HTDemucs checkpoint completed the same 4.50 s fixture in one CUDA run
at 9.66 s and 826 MiB peak. The CPU and CUDA test suites each passed all six checks. The
CUDA C ABI and asynchronous server endpoint produced byte-identical Small WAVs. The C ABI
also passed cancellation between chunks and preserved the frame count and sample rate of
a 48 kHz mono input while returning stereo stems.
