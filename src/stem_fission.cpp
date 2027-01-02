// Native inference port of Meta Stem Fission (MIT). See docs/licenses/stem-fission.txt.
#include "stem_fission.h"

#include "ggml-alloc.h"
#include "gguf_model.h"
#include "stem_fission_dsp.h"

#include <limits>
#include <mutex>
#include <random>

namespace st {
namespace {

using namespace fission;
using Tensor = ggml_tensor*;
using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
using Allocator = std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>;

constexpr int head_dim = 64;
constexpr int n_layers = 8;
constexpr int tiles_per_graph = 4;
constexpr int gpu_axial_tiles_per_graph = 32;

struct Config {
    int encoder_dim, encoder_depth, dim, heads, bands, spectral_dim, spectral_heads;
    int networks, stems_per_network, conv_kernel;
    bool residual, refine, value_gain, band_bias, extend_edges, loudest_channel;
    std::array<int, n_layers> strides;
};

Config get_config(const std::string& variant) {
    if (variant == "v1-Small")
        return {1024, 24, 384, 6, 128, 128, 4, 1, 4, 9,
                false, false, true, false, true, false, {1, 2, 4, 8, 8, 4, 2, 1}};
    if (variant == "v1-Large")
        return {1280, 32, 512, 8, 256, 192, 8, 3, 1, 0,
                true, true, false, false, true, false, {1, 1, 1, 1, 1, 1, 1, 1}};
    if (variant == "dereverb-v1-Large")
        return {1280, 32, 512, 8, 256, 192, 8, 1, 1, 0,
                true, false, true, true, false, true, {1, 1, 1, 1, 1, 1, 1, 1}};
    throw gguf_error("unknown Stem Fission variant: " + variant);
}

// Device-resident input or result that outlives individual graph evaluations.
struct Storage {
    Context ctx{ggml_init({ggml_tensor_overhead(), nullptr, true}), ggml_free};
    Buffer buffer{nullptr, ggml_backend_buffer_free};
    Tensor tensor;

    Storage(ggml_backend_t backend, int d, int t, int b = 1, ggml_type type = GGML_TYPE_F32) {
        if (!ctx) throw std::bad_alloc();
        tensor = ggml_new_tensor_3d(ctx.get(), type, d, t, b);
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        if (!buffer) throw std::runtime_error("Stem Fission: cannot allocate a backend tensor");
    }

    void set(const void* data) const {
        ggml_backend_tensor_set(tensor, data, 0, ggml_nbytes(tensor));
    }
};

class Graph {
    static constexpr int nodes_per_tile = 512;
    ggml_backend_t backend_;
    ggml_gallocr_t alloc_;
    Context ctx_;
    ggml_cgraph* graph_;

public:
    Graph(ggml_backend_t backend, ggml_gallocr_t alloc, int tiles)
        : backend_(backend), alloc_(alloc),
          ctx_(ggml_init({tiles * nodes_per_tile * 2 * ggml_tensor_overhead() +
                         ggml_graph_overhead_custom(tiles * nodes_per_tile, false), nullptr, true}), ggml_free) {
        if (!ctx_) throw std::bad_alloc();
        graph_ = ggml_new_graph_custom(*this, tiles * nodes_per_tile, false);
    }

    operator ggml_context*() const { return ctx_.get(); }

    bool supports(Tensor op) const { return ggml_backend_supports_op(backend_, op); }

    void copy_to(Tensor result, Tensor dest) const {
        ggml_build_forward_expand(graph_, ggml_cpy(*this, result, dest));
    }

    void compute() const {
        for (int i = 0; i < ggml_graph_n_nodes(graph_); ++i) {
            Tensor node = ggml_graph_node(graph_, i);
            if (!supports(node)) {
                throw std::runtime_error(std::string("Stem Fission: ") + ggml_backend_name(backend_) +
                                         " does not support " + ggml_op_desc(node));
            }
        }
        if (!ggml_gallocr_alloc_graph(alloc_, graph_))
            throw std::runtime_error("Stem Fission: cannot allocate graph workspace");
        std::string error;
        if (!graph_compute_checked(backend_, graph_, "Stem Fission", error)) throw std::runtime_error(error);
    }

    void write(Tensor result, Tensor dest) const {
        copy_to(result, dest);
        compute();
    }
};

Tensor expect(const GgufModel& weights, const std::string& name,
              int64_t d, int64_t t = 1, int64_t b = 1, int64_t n = 1, bool f16 = false) {
    Tensor w = weights.get(name);
    if (w->ne[0] != d || w->ne[1] != t || w->ne[2] != b || w->ne[3] != n ||
        (w->type != GGML_TYPE_F32 && !(f16 && w->type == GGML_TYPE_F16)))
        throw gguf_error("incompatible Stem Fission tensor: " + name);
    return w;
}

Tensor linear(const Graph& g, const GgufModel& w, const std::string& name, Tensor x, int width, bool bias = true) {
    x = ggml_mul_mat(g, expect(w, name + ".weight", x->ne[0], width, 1, 1, true), x);
    return bias ? ggml_add(g, x, expect(w, name + ".bias", width)) : x;
}

Tensor norm(const Graph& g, const GgufModel& w, const std::string& name, Tensor x, float eps, bool rms = true) {
    x = rms ? ggml_rms_norm(g, x, eps) : ggml_norm(g, x, eps);
    x = ggml_mul(g, x, expect(w, name + ".weight", x->ne[0]));
    return rms ? x : ggml_add(g, x, expect(w, name + ".bias", x->ne[0]));
}

Tensor slice(const Graph& g, Tensor x, int begin, int count) {
    return ggml_view_3d(g, x, x->ne[0], x->ne[1], count, x->nb[1], x->nb[2], begin * x->nb[2]);
}

Tensor channel_slice(const Graph& g, Tensor x, int begin, int count) {
    return ggml_view_4d(g, x, count, x->ne[1], x->ne[2], x->ne[3],
                        x->nb[1], x->nb[2], x->nb[3], begin * x->nb[0]);
}

Tensor frame_band_swap(const Graph& g, Tensor x) {
    return ggml_permute(g, x, 0, 2, 1, 3);
}

// [frequency, frame, channel] -> [channel, frequency, frame]. Keep the
// columns and convolution matrix in the same order as the PyTorch weights.
Tensor conv2(const Graph& g, const GgufModel& w, const std::string& name, Tensor x,
             int width, int kx, int ky, int sx = 1, int sy = 1, int pad = 0) {
    Tensor kernel = expect(w, name + ".weight", kx, ky, x->ne[2], width, true);
    Tensor cols = ggml_im2col(g, kernel, x, sx, sy, pad, pad, 1, 1, true, kernel->type);
    Tensor y = ggml_mul_mat(g, ggml_reshape_2d(g, kernel, cols->ne[0], width),
                           ggml_reshape_2d(g, cols, cols->ne[0], cols->ne[1] * cols->ne[2]));
    return ggml_reshape_3d(g, ggml_add(g, y, expect(w, name + ".bias", width)), width, cols->ne[1], cols->ne[2]);
}

Tensor depthwise(const Graph& g, const GgufModel& w, const std::string& name, Tensor x, int k, int stride = 1) {
    const auto d = x->ne[0], t = x->ne[1], batch = x->ne[2];
    Tensor input = ggml_reshape_4d(g, x, d, t, 1, batch);
    // The backend reads input and kernel in the same layout. Keep PyTorch's
    // [tap, 1, 1, channel] kernel and make the input time-contiguous as well.
    input = ggml_cont(g, ggml_permute(g, input, 2, 0, 1, 3)); // [time, 1, channel, batch]
    Tensor kernel = expect(w, name + ".weight", k, 1, d, 1, true);
    kernel = ggml_reshape_4d(g, kernel, k, 1, 1, d);
    Tensor y = ggml_conv_2d_dw_direct(g, kernel, input, stride, 1, k / 2, 0, 1, 1);
    y = ggml_cont(g, ggml_permute(g, y, 1, 2, 0, 3));
    y = ggml_add(g, y, expect(w, name + ".bias", d));
    return ggml_reshape_3d(g, y, d, (t - 1) / stride + 1, batch);
}

// q, k, v are [head width, sequence, head, independent sequence batch].
// Flash attention avoids allocating the attention matrix. Unsupported kernels
// use the same attention with explicit scores, bounded by the caller's tiles.
Tensor attention(const Graph& g, Tensor q, Tensor k, Tensor v, bool mixed_precision, Tensor bias = nullptr) {
    const auto d = q->ne[0];
    const float scale = 1.f / std::sqrt((float)d);
    if (mixed_precision) {
        Tensor mask = bias ? ggml_cast(g, bias, GGML_TYPE_F16) : nullptr;
        auto cast_kv = [&](Tensor x) {
            Tensor y = ggml_cast(g, x, GGML_TYPE_F16);
            return g.supports(y) ? y : ggml_cast(g, ggml_cont(g, x), GGML_TYPE_F16);
        };
        auto flash = [&](Tensor fq, Tensor fk, Tensor fv) {
            return ggml_flash_attn_ext(g, fq, cast_kv(fk), cast_kv(fv), mask, scale, 0, 0);
        };
        Tensor y = flash(q, k, v);
        if (g.supports(y)) return y;
        if (!ggml_is_contiguous(q)) {
            q = ggml_cont(g, q);
            y = flash(q, k, v);
            if (g.supports(y)) return y;
        }

        // Spectral heads are 24 or 32 wide. Use the smallest supported width
        // to limit extra padding, copies and attention work.
        for (const int width : {32, head_dim}) {
            if (width <= d) continue;
            const int pad = width - (int)d;
            y = flash(ggml_pad(g, q, pad, 0, 0, 0), ggml_pad(g, k, pad, 0, 0, 0),
                      ggml_pad(g, v, pad, 0, 0, 0));
            if (g.supports(y)) return ggml_cont(g, channel_slice(g, y, 0, (int)d));
        }
    }
    if (!ggml_is_contiguous(q)) q = ggml_cont(g, q);
    if (!ggml_is_contiguous(k)) k = ggml_cont(g, k);
    Tensor scores = ggml_scale(g, ggml_mul_mat(g, k, q), scale);
    if (bias) scores = ggml_add(g, scores, bias);
    Tensor probabilities = ggml_soft_max_inplace(g, scores);
    Tensor y = ggml_mul_mat(g, ggml_cont(g, ggml_transpose(g, v)), probabilities);
    return ggml_cont(g, ggml_permute(g, y, 0, 2, 1, 3)); // [head width, head, query, batch]
}

Tensor encoder_rotate(const Graph& g, Tensor x, Tensor cosine, Tensor sine) {
    // x is [head width, head, token]. Rotate adjacent pairs with the precomputed
    // 2-D grid frequencies, then return [head width, token, head].
    const auto d = x->ne[0], h = x->ne[1], n = x->ne[2];
    auto* pairs = ggml_reshape_4d(g, ggml_cont(g, x), 2, d / 2, h, n);
    Tensor real = ggml_view_4d(g, pairs, 1, d / 2, h, n, 2 * sizeof(float), d * sizeof(float), d * h * sizeof(float), 0);
    Tensor imag = ggml_view_4d(g, pairs, 1, d / 2, h, n, 2 * sizeof(float), d * sizeof(float), d * h * sizeof(float), sizeof(float));
    // Multiplication broadcasts [1, d / 2, 1, token] over all heads.
    Tensor a = ggml_sub(g, ggml_mul(g, real, cosine), ggml_mul(g, imag, sine));
    Tensor b = ggml_add(g, ggml_mul(g, real, sine), ggml_mul(g, imag, cosine));
    Tensor rotated = ggml_reshape_3d(g, ggml_concat(g, a, b, 0), d, h, n);
    return ggml_cont(g, ggml_permute(g, rotated, 0, 2, 1, 3));
}

class Network {
    const GgufModel& w_;
    const Config& c_;
    const SeparateOptions& options_;
    const bool mixed_precision_ = w_.get("encoder.patch_embedding.weight")->type == GGML_TYPE_F16;
    ggml_backend_t backend_ = w_.backend;
    Allocator alloc_{ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_)), ggml_gallocr_free};

    using Store = std::unique_ptr<Storage>;

    Store storage(int d, int t, int b = 1, ggml_type type = GGML_TYPE_F32) const {
        return std::make_unique<Storage>(backend_, d, t, b, type);
    }

    Graph graph(int tiles = 1) const {
        if (options_.should_cancel && options_.should_cancel()) throw Cancelled();
        return {backend_, alloc_.get(), tiles};
    }

    Tensor spectral_attention(const Graph& g, const std::string& name, Tensor x, int queries) const {
        const int d = c_.spectral_dim / c_.spectral_heads, heads = c_.spectral_heads;
        const auto frames = x->ne[2], keys = x->ne[1];
        Tensor kv = linear(g, w_, name + ".key_value", norm(g, w_, name + ".norm", x, 1e-6f),
                           2 * c_.spectral_dim, false);
        kv = ggml_reshape_4d(g, kv, 2 * d, heads, keys, frames);
        Tensor k = ggml_cont(g, ggml_permute(g, channel_slice(g, kv, 0, d), 0, 2, 1, 3));
        Tensor v = ggml_cont(g, ggml_permute(g, channel_slice(g, kv, d, d), 0, 2, 1, 3));
        Tensor q = expect(w_, name + ".queries", d, queries, heads);
        q = ggml_repeat_4d(g, q, d, queries, heads, frames);
        Tensor bias = expect(w_, name + ".bias", keys, queries, heads);
        Tensor y = attention(g, q, k, v, mixed_precision_, bias);
        y = linear(g, w_, name + ".out", ggml_reshape_3d(g, y, c_.spectral_dim, queries, frames), c_.spectral_dim, false);
        Tensor ff = linear(g, w_, name + ".feed_forward_in", norm(g, w_, name + ".feed_forward_norm", y, 1e-6f),
                           4 * c_.spectral_dim);
        return ggml_add(g, y, linear(g, w_, name + ".feed_forward_out", ggml_swiglu_swapped(g, ff), c_.spectral_dim));
    }

    Store spectral(const std::string& net, Tensor input, int output_channels, bool encode) const {
        const std::string name = net + (encode ? ".encoder" : ".decoder");
        const int query = encode ? c_.bands : bins;
        const int frames = (int)input->ne[2];
        auto out = storage(output_channels, query, frames);
        // There are two 3x3 convolutions around frame-independent attention.
        // Keep both halo frames so each committed frame sees its exact neighbors.
        constexpr int tile = 32;
        for (int start = 0; start < frames; start += tile * tiles_per_graph) {
            auto g = graph(tiles_per_graph);
            const int end = std::min(frames, start + tile * tiles_per_graph);
            for (int off = start; off < end; off += tile) {
                const int count = std::min(tile, end - off);
                const int lo = std::max(0, off - 2), hi = std::min(frames, off + count + 2);
                auto x = slice(g, input, lo, hi - lo);
                x = ggml_cont(g, ggml_permute(g, x, 2, 0, 1, 3));
                x = conv2(g, w_, name + ".conv_in", x, c_.spectral_dim, 3, 3, 1, 1, 1);
                if (encode) x = norm(g, w_, name + ".norm_in", x, 1e-6f);
                x = spectral_attention(g, name + ".attention", x, query);
                x = ggml_cont(g, ggml_permute(g, x, 2, 0, 1, 3));
                x = conv2(g, w_, name + ".conv_out", x, output_channels, 3, 3, 1, 1, 1);
                if (encode) x = norm(g, w_, name + ".norm_out", x, 1e-6f);
                g.copy_to(slice(g, x, off - lo, count), slice(g, out->tensor, off, count));
            }
            g.compute();
        }
        return out;
    }

    Tensor axial_block(const Graph& g, const std::string& name, Tensor x, Tensor positions, bool time) const {
        const int heads = c_.heads, d = c_.dim;
        const auto length = x->ne[1], batch = x->ne[2];
        const std::string attn = name + ".attention";
        Tensor normed = norm(g, w_, attn + ".norm", x, 1e-24f);
        Tensor packed = linear(g, w_, attn + ".qkv", normed, 3 * heads * head_dim, false);
        const size_t head_bytes = head_dim * packed->nb[0];
        auto packed_heads = [&](int first, int count) {
            return ggml_view_4d(g, packed, head_dim, count, length, batch, head_bytes,
                                packed->nb[1], packed->nb[2], first * head_bytes);
        };
        // Q and K are adjacent in the projection and have the same rotation.
        // Rotate both in one operation without unpacking either set of heads.
        Tensor qk = packed_heads(0, 2 * heads);
        Tensor rotated = ggml_rope(g, qk, positions, head_dim, 0);
        if (!g.supports(rotated)) rotated = ggml_rope(g, ggml_cont(g, qk), positions, head_dim, 0);
        auto rotated_heads = [&](int first) {
            return ggml_view_4d(g, rotated, head_dim, heads, length, batch, rotated->nb[1],
                                rotated->nb[2], rotated->nb[3], first * rotated->nb[1]);
        };
        Tensor q = rotated_heads(0), k = rotated_heads(heads), v = packed_heads(2 * heads, heads);
        Tensor bias = !time && c_.band_bias ? expect(w_, attn + ".bias", length, length, heads) : nullptr;
        Tensor y = attention(g, frame_band_swap(g, q), frame_band_swap(g, k), frame_band_swap(g, v),
                             mixed_precision_, bias);
        if (c_.value_gain) {
            Tensor gain = ggml_reshape_4d(g, expect(w_, attn + ".value_gain", 1, 1, heads), 1, heads, 1, 1);
            y = ggml_add(g, y, ggml_mul(g, v, gain));
        }
        Tensor gate = ggml_sigmoid(g, linear(g, w_, attn + ".gate", normed, heads));
        y = ggml_mul(g, y, ggml_reshape_4d(g, gate, 1, heads, length, batch));
        x = ggml_add(g, x, linear(g, w_, attn + ".out", ggml_reshape_3d(g, y, heads * head_dim, length, batch), d, false));
        if (time && c_.conv_kernel) {
            const std::string conv = name + ".conv";
            y = linear(g, w_, conv + ".proj_in", norm(g, w_, conv + ".norm_in", x, 1e-24f), 2 * d);
            Tensor value = channel_slice(g, y, 0, d), gate = channel_slice(g, y, d, d);
            y = ggml_mul(g, ggml_cont(g, value), ggml_sigmoid(g, ggml_cont(g, gate)));
            y = depthwise(g, w_, conv + ".conv", y, c_.conv_kernel);
            x = ggml_add(g, x, linear(g, w_, conv + ".proj_out", ggml_silu(g, norm(g, w_, conv + ".norm_out", y, 1e-24f)), d));
        }
        y = linear(g, w_, name + ".feed_forward.1", norm(g, w_, name + ".feed_forward.0", x, 1e-24f), 4 * d);
        y = linear(g, w_, name + ".feed_forward.3", ggml_gelu_erf(g, y), d);
        // Put the biased projection first for backend writeback fusion.
        return norm(g, w_, name + ".norm", ggml_add(g, y, x), 1e-24f);
    }

    void axial(const std::string& name, Tensor input, Tensor output, bool time, Tensor residual = nullptr) const {
        const int length = (int)input->ne[time ? 2 : 1], batch = (int)input->ne[time ? 1 : 2];
        auto positions = storage(length, 1, 1, GGML_TYPE_I32);
        std::vector<int32_t> indices(length);
        std::iota(indices.begin(), indices.end(), 0);
        positions->set(indices.data());
        const int tile = std::min(32, std::max(1, 8192 / length));
        const auto device = ggml_backend_get_device(backend_);
        const auto type = device ? ggml_backend_dev_type(device) : GGML_BACKEND_DEVICE_TYPE_CPU;
        const bool gpu = type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
        const int group = gpu && mixed_precision_ ? gpu_axial_tiles_per_graph : tiles_per_graph;
        for (int start = 0; start < batch; start += tile * group) {
            // Keep whole attention sequences within each tile and share one
            // graph evaluation across independent tiles.
            const int end = std::min(batch, start + tile * group);
            auto g = graph((end - start + tile - 1) / tile);
            Tensor x = time ? frame_band_swap(g, input) : input;
            Tensor dest = time ? frame_band_swap(g, output) : output;
            for (int off = start; off < end; off += tile) {
                const int count = std::min(tile, end - off);
                Tensor y = axial_block(g, name, ggml_cont(g, slice(g, x, off, count)), positions->tensor, time);
                // The band pass batches frames. Add their encoder conditioning
                // before writing the tile, omitting frames beyond the encoder's input.
                if (residual && off < residual->ne[2]) {
                    const int active = std::min(count, (int)residual->ne[2] - off);
                    Tensor r = slice(g, residual, off, active);
                    if (active < count) r = ggml_pad(g, r, 0, 0, count - active, 0);
                    y = ggml_add(g, y, r);
                }
                g.copy_to(y, slice(g, dest, off, count));
            }
            g.compute();
        }
    }

    Store adapter(const std::string& name, Tensor features, int stride) const {
        auto g = graph();
        const int count = (int)(features->ne[2] - 1) / stride + 1;
        Tensor x = ggml_view_3d(g, features, feature_dim, features->ne[1], count,
                                features->nb[1], stride * features->nb[2], 0);
        x = ggml_mul(g, x, expect(w_, name + ".layer_weight", feature_dim, c_.encoder_depth + 1));
        x = ggml_sum_rows(g, ggml_cont(g, ggml_permute(g, x, 1, 0, 2, 3)));
        x = ggml_add(g, ggml_reshape_2d(g, x, feature_dim, count), expect(w_, name + ".layer_bias", feature_dim));
        x = ggml_gelu_erf(g, linear(g, w_, name + ".proj_in", x, c_.dim));
        x = depthwise(g, w_, name + ".conv", linear(g, w_, name + ".proj_out", x, c_.dim), 3);
        auto out = storage(c_.dim, 1, count);
        g.write(ggml_reshape_3d(g, x, c_.dim, 1, count), out->tensor);
        return out;
    }

    Store conditioned(Tensor x, Tensor residual, Tensor embedding = nullptr, int pass = 0) const {
        auto g = graph();
        if (embedding) {
            Tensor e = ggml_view_1d(g, embedding, c_.dim, pass * embedding->nb[1]);
            x = ggml_add(g, x, e);
        }
        Tensor padded = ggml_pad(g, residual, 0, 0, (int)(x->ne[2] - residual->ne[2]), 0);
        auto out = storage(c_.dim, c_.bands, (int)x->ne[2]);
        g.write(ggml_add(g, x, padded), out->tensor);
        return out;
    }

    Store downsample(const std::string& name, Tensor x) const {
        auto g = graph();
        x = depthwise(g, w_, name + ".conv", ggml_cont(g, frame_band_swap(g, x)), 5, 2);
        x = ggml_silu(g, norm(g, w_, name + ".norm", linear(g, w_, name + ".proj", x, c_.dim), 1e-24f));
        auto out = storage(c_.dim, c_.bands, (int)x->ne[1]);
        g.write(frame_band_swap(g, x), out->tensor);
        return out;
    }

    Store upsample(const std::string& name, Tensor x, Tensor skip) const {
        const int frames = (int)skip->ne[2], last = (int)x->ne[2] - 1;
        auto left = storage(frames, c_.bands, 1, GGML_TYPE_I32);
        auto right = storage(frames, c_.bands, 1, GGML_TYPE_I32);
        std::vector<int32_t> l(frames * c_.bands), r(l.size());
        for (int b = 0; b < c_.bands; ++b) {
            for (int f = 0; f < frames; ++f) {
                l[b * frames + f] = f / 2;
                r[b * frames + f] = std::min(last, (f + 1) / 2);
            }
        }
        left->set(l.data());
        right->set(r.data());
        auto g = graph();
        x = frame_band_swap(g, x);
        Tensor a = ggml_get_rows(g, x, left->tensor);
        Tensor b = ggml_get_rows(g, x, right->tensor);
        Tensor y = frame_band_swap(g, ggml_scale(g, ggml_add(g, a, b), .5f));
        auto out = storage(c_.dim, c_.bands, frames);
        g.write(ggml_add(g, linear(g, w_, name + ".proj", skip, c_.dim), y), out->tensor);
        return out;
    }

    void pool_features(Tensor x, Tensor features, int layer, Tensor left, Tensor right, Tensor weight) const {
        auto g = graph();
        const auto steps = x->ne[1] / patches;
        Tensor grouped = ggml_reshape_3d(g, x, c_.encoder_dim / 128, feature_dim, steps);
        Tensor pooled = ggml_reshape_2d(g, ggml_sum_rows(g, grouped), feature_dim, steps);
        pooled = ggml_scale(g, pooled, 128.f / c_.encoder_dim);
        Tensor a = ggml_get_rows(g, pooled, left), b = ggml_get_rows(g, pooled, right);
        Tensor y = ggml_add(g, a, ggml_mul(g, ggml_sub(g, b, a), weight));
        Tensor dest = ggml_view_2d(g, features, feature_dim, features->ne[2], features->nb[2], layer * features->nb[1]);
        g.write(ggml_norm(g, y, 1e-5f), dest);
    }

    Tensor encoder_block(const Graph& g, Tensor x, const std::string& name, Tensor cosine, Tensor sine) const {
        constexpr int heads = 16;
        const int dim = c_.encoder_dim, d = dim / heads;
        const auto count = x->ne[1];
        Tensor qkv = linear(g, w_, name + ".qkv", norm(g, w_, name + ".attention_norm", x, 1e-5f, false), 3 * dim);
        auto head = [&](int i) {
            return ggml_reshape_3d(g, ggml_cont(g, channel_slice(g, qkv, i * dim, dim)), d, heads, count);
        };
        Tensor q = encoder_rotate(g, head(0), cosine, sine);
        Tensor k = encoder_rotate(g, head(1), cosine, sine);
        Tensor v = ggml_cont(g, ggml_permute(g, head(2), 0, 2, 1, 3));
        Tensor y = ggml_reshape_2d(g, attention(g, q, k, v, mixed_precision_), dim, count);
        x = ggml_add(g, x, linear(g, w_, name + ".attention_out", y, dim));
        y = linear(g, w_, name + ".feed_forward_in", norm(g, w_, name + ".feed_forward_norm", x, 1e-5f, false), 8 * dim);
        return ggml_add(g, x, linear(g, w_, name + ".feed_forward_out", ggml_swiglu(g, y), dim));
    }

    Store features(const float* audio, int samples) const {
        const int frames = (samples + hop - 1) / hop;
        std::vector<float> mono(samples);
        if (c_.loudest_channel) {
            const float* r = audio + chunk_size;
            const double l2 = std::inner_product(audio, audio + samples, audio, 0.0);
            const double r2 = std::inner_product(r, r + samples, r, 0.0);
            std::copy_n(r2 > l2 ? r : audio, samples, mono.begin());
        } else {
            for (int i = 0; i < samples; ++i) mono[i] = .5f * (audio[i] + audio[i + chunk_size]);
        }
        int steps = 0;
        const auto mel = log_mel(mono, steps);
        const int tokens = steps * patches;
        auto x = storage(c_.encoder_dim, tokens);
        {
            auto input = storage(mel_bins, steps * patch_frames);
            input->set(mel.data());
            auto g = graph();
            Tensor patches_embedded = conv2(g, w_, "encoder.patch_embedding", input->tensor, c_.encoder_dim,
                                            patch_bins, patch_frames, patch_bins, patch_frames);
            auto* flat = ggml_reshape_2d(g, patches_embedded, c_.encoder_dim, tokens);
            g.write(norm(g, w_, "encoder.patch_norm", flat, 1e-5f, false), x->tensor);
        }

        const int pairs_per_axis = c_.encoder_dim / 16 / 4;
        auto cosine = storage(2 * pairs_per_axis, 1, tokens);
        auto sine = storage(2 * pairs_per_axis, 1, tokens);
        std::vector<float> cos_values(tokens * 2 * pairs_per_axis), sin_values(cos_values.size());
        for (int t = 0; t < tokens; ++t) {
            const float axes[] = {steps == 1 ? -1.f : -1.f + 2.f * (t / patches) / (steps - 1),
                                  -1.f + 2.f * (t % patches) / (patches - 1)};
            for (int axis = 0; axis < 2; ++axis) {
                for (int i = 0; i < pairs_per_axis; ++i) {
                    const float angle = (float)M_PI * std::pow(112.f, (float)i / (pairs_per_axis - 1)) * axes[axis];
                    const int index = (t * 2 + axis) * pairs_per_axis + i;
                    cos_values[index] = std::cos(angle);
                    sin_values[index] = std::sin(angle);
                }
            }
        }
        cosine->set(cos_values.data());
        sine->set(sin_values.data());

        auto left = storage(frames, 1, 1, GGML_TYPE_I32);
        auto right = storage(frames, 1, 1, GGML_TYPE_I32);
        auto weight = storage(1, frames);
        std::vector<int32_t> l(frames), r(frames);
        std::vector<float> alpha(frames);
        for (int i = 0; i < frames; ++i) {
            const float pos = std::clamp((i * 240.f - 479.5f) / 960.f, 0.f, (float)(steps - 1));
            l[i] = (int)pos;
            r[i] = std::min(l[i] + 1, steps - 1);
            alpha[i] = pos - l[i];
        }
        left->set(l.data());
        right->set(r.data());
        weight->set(alpha.data());

        auto result = storage(feature_dim, c_.encoder_depth + 1, frames);
        auto next = storage(c_.encoder_dim, tokens);
        pool_features(x->tensor, result->tensor, 0, left->tensor, right->tensor, weight->tensor);
        for (int i = 0; i < c_.encoder_depth; ++i) {
            auto g = graph();
            Tensor cos = ggml_reshape_4d(g, cosine->tensor, 1, 2 * pairs_per_axis, 1, tokens);
            Tensor sin = ggml_reshape_4d(g, sine->tensor, 1, 2 * pairs_per_axis, 1, tokens);
            Tensor y = encoder_block(g, x->tensor, "encoder.blocks." + std::to_string(i), cos, sin);
            if (i + 1 == c_.encoder_depth) y = norm(g, w_, "encoder.norm", y, 1e-5f, false);
            g.write(y, next->tensor);
            std::swap(x, next);
            pool_features(x->tensor, result->tensor, i + 1, left->tensor, right->tensor, weight->tensor);
        }
        return result;
    }

    Store masks(const std::string& name, Tensor spectrum, const std::vector<Store>& residuals,
                int mask_channels, int pass) const {
        auto x = spectral(name, spectrum, c_.dim, true);
        Tensor embedding = c_.refine ? expect(w_, name + ".pass_embedding", c_.dim, 3) : nullptr;
        x = conditioned(x->tensor, residuals[0]->tensor, embedding, pass);
        std::vector<Store> skips;
        Store axial_scratch;
        int stride = 1;
        for (int i = 0; i < n_layers; ++i) {
            const int next_stride = c_.strides[i];
            if (next_stride != stride) axial_scratch.reset();
            if (next_stride > stride) {
                auto down = downsample(name + ".downsample." + std::to_string(skips.size()), x->tensor);
                skips.push_back(std::move(x));
                x = std::move(down);
            } else if (next_stride < stride) {
                x = upsample(name + ".upsample." + std::to_string(skips.size() - 1), x->tensor, skips.back()->tensor);
                skips.pop_back();
            }
            stride = next_stride;
            const std::string layer = name + ".layers." + std::to_string(i);
            if (!axial_scratch) axial_scratch = storage(c_.dim, (int)x->tensor->ne[1], (int)x->tensor->ne[2]);
            // The time pass completes before the band pass overwrites x.
            axial(layer + ".time", x->tensor, axial_scratch->tensor, true);
            axial(layer + ".band", axial_scratch->tensor, x->tensor, false, residuals[i + 1]->tensor);
        }
        axial_scratch.reset();
        return spectral(name, x->tensor, mask_channels, false);
    }

    std::vector<float> estimate(const std::string& name, const std::vector<float>& input,
                                int inputs, int outputs, const std::vector<Store>& residuals, int pass) const {
        static const FFT fft(fft_size);
        const int spectral_channels = 2 * channels * inputs;
        const int mask_channels = spectral_channels * outputs;
        const int spectra = channels * inputs;
        std::vector<std::vector<cplx>> spec(spectra);
        std::vector<float> values((size_t)spectral_channels * bins * chunk_frames);
        for (int c = 0; c < spectra; ++c) {
            int frames;
            spec[c] = torch_stft(fft, input.data() + c * chunk_size, chunk_size, hop, false, frames);
            for (int f = 0; f < bins; ++f) {
                for (int t = 0; t < frames; ++t) {
                    const cplx z = spec[c][f * frames + t];
                    const size_t offset = ((size_t)t * bins + f) * spectral_channels + 2 * c;
                    values[offset] = (float)z.real();
                    values[offset + 1] = (float)z.imag();
                }
            }
        }
        auto spectrum = storage(spectral_channels, bins, chunk_frames);
        spectrum->set(values.data());
        auto masks_out = masks(name, spectrum->tensor, residuals, mask_channels, pass);
        values.resize((size_t)mask_channels * bins * chunk_frames);
        ggml_backend_tensor_get(masks_out->tensor, values.data(), 0, values.size() * sizeof(float));

        std::vector<float> estimates((size_t)outputs * channels * chunk_size);
        std::vector<cplx> masked((size_t)bins * chunk_frames);
        for (int out = 0; out < outputs; ++out) {
            for (int c = 0; c < channels; ++c) {
                for (int f = 0; f < bins; ++f) {
                    for (int t = 0; t < chunk_frames; ++t) {
                        const size_t base = ((size_t)t * bins + f) * mask_channels + out * spectra + c;
                        const int bin = f * chunk_frames + t;
                        cplx value = 0;
                        for (int i = 0; i < inputs; ++i) {
                            const size_t index = base + i * channels;
                            value += cplx(values[index], values[index + outputs * spectra]) * spec[i * channels + c][bin];
                        }
                        masked[bin] = value;
                    }
                }
                const auto wave = torch_istft(fft, masked, chunk_frames, hop, false);
                std::copy(wave.begin(), wave.end(), estimates.begin() + (out * channels + c) * chunk_size);
            }
        }
        return estimates;
    }

public:
    Network(const GgufModel& weights, const Config& config, const SeparateOptions& options)
        : w_(weights), c_(config), options_(options) {
        if (!alloc_) throw std::bad_alloc();
    }

    std::vector<float> chunk(const std::vector<float>& mixture, int samples, int passes) const {
        const auto f = features(mixture.data(), samples);
        const size_t stereo = (size_t)chunk_size * channels;
        std::vector<float> out((size_t)c_.networks * c_.stems_per_network * stereo);
        for (int net = 0; net < c_.networks; ++net) {
            const std::string name = "net." + std::to_string(net);
            std::vector<Store> residuals;
            residuals.push_back(adapter(name + ".adapters.0", f->tensor, 1));
            for (int i = 0; i < n_layers; ++i)
                residuals.push_back(adapter(name + ".adapters." + std::to_string(i + 1), f->tensor, c_.strides[i]));

            if (!c_.refine) {
                const auto estimates = estimate(name, mixture, 1, c_.stems_per_network, residuals, 0);
                if (c_.stems_per_network == 4) {
                    // Small predicts drums, bass, other, vocals. The public order is vocals first.
                    for (int s = 0; s < 4; ++s)
                        std::copy_n(estimates.data() + s * stereo, stereo, out.data() + ((s + 1) % 4) * stereo);
                } else {
                    std::copy(estimates.begin(), estimates.end(), out.begin() + net * stereo);
                }
                continue;
            }

            std::vector<float> estimates(2 * stereo);
            for (size_t i = 0; i < stereo; ++i) estimates[i] = estimates[stereo + i] = .5f * mixture[i];
            for (int pass = 0; pass < passes; ++pass) {
                estimates = estimate(name, estimates, 2, 2, residuals, pass);
                for (size_t i = 0; i < stereo; ++i) {
                    const float correction = .5f * (mixture[i] - (estimates[i] + estimates[stereo + i]));
                    estimates[i] += correction;
                    estimates[stereo + i] += correction;
                }
            }
            std::copy_n(estimates.data(), stereo, out.data() + net * stereo);
        }
        return out;
    }
};

GgufModel open_weights(const std::string& path, const char* device, int threads) {
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(make_backend(threads, device), ggml_backend_free);
    if (!backend) throw std::runtime_error("Stem Fission: no inference backend available");
    auto weights = load_gguf(path.c_str(), backend.get());
    weights.owns_backend = true;
    backend.release();
    return weights;
}

class StemFission final : public Separator {
    GgufModel weights_;
    Config config_;
    std::string name_;
    std::string arch_ = "stem_fission";
    std::vector<std::string> sources_;
    int overlap_;
    int passes_;
    mutable std::mutex mutex_;

public:
    StemFission(const std::string& path, const char* device, int threads)
        : weights_(open_weights(path, device, threads)),
          config_(get_config(weights_.string("stem_fission.variant"))), name_(weights_.string("stems.model")) {
        sources_ = config_.loudest_channel ? std::vector<std::string>{"vocals", "reverb"}
                                          : std::vector<std::string>{"vocals", "drums", "bass", "other"};
        const auto quality = weights_.string("stem_fission.quality");
        if (quality != "medium" && quality != "high" && quality != "highest")
            throw gguf_error("unknown Stem Fission quality: " + quality);
        overlap_ = quality == "highest" ? 4 : 2;
        passes_ = config_.refine && quality != "medium" ? 3 : 1;
    }

    const std::string& name() const override { return name_; }
    const std::string& architecture() const override { return arch_; }
    const std::vector<std::string>& sources() const override { return sources_; }
    int samplerate() const override { return rate; }
    int audio_channels() const override { return channels; }
    int segment_samples() const override { return chunk_size; }
    int n_models() const override { return config_.networks; }
    const char* backend_name() const override { return ggml_backend_name(weights_.backend); }

    std::vector<float> separate(const float* mix, int len, const SeparateOptions& opt) const override {
        constexpr int max_shift = rate / 2;
        if (!mix || len <= 0) throw std::invalid_argument("empty input");
        if (len > std::numeric_limits<int>::max() - 2 * chunk_size - max_shift)
            throw std::invalid_argument("input is too long");
        if (!(opt.overlap < 1.0f)) throw std::invalid_argument("overlap must be < 1");
        const int step = opt.overlap < 0.f ? chunk_size / overlap_
                                          : std::max(1, (int)std::lround(chunk_size * (1.f - opt.overlap)));
        const int n_stems = config_.networks * config_.stems_per_network;
        const size_t plane = (size_t)channels * len;
        std::vector<float> result(sources_.size() * plane);

        struct Run { int shift; ChunkPlan plan; };
        std::mt19937 rng(opt.seed);
        std::uniform_int_distribution<int> offset(0, max_shift - 1);
        std::vector<Run> runs;
        size_t total = 0;
        for (int i = 0; i < std::max(1, opt.shifts); ++i) {
            const int shift = opt.shifts > 0 ? max_shift - offset(rng) : 0;
            auto plan = plan_chunks(len + shift, step, config_.extend_edges);
            total += plan.starts.size();
            if (total > (size_t)std::numeric_limits<int>::max()) throw std::invalid_argument("too many Stem Fission chunks");
            runs.push_back({shift, std::move(plan)});
        }

        std::lock_guard<std::mutex> lock(mutex_);
        Network network(weights_, config_, opt);
        std::vector<float> chunk(channels * chunk_size);
        int done = 0;
        for (const auto& run : runs) {
            const int song_length = len + run.shift;
            const int padding = run.plan.padding;
            const int padded_length = song_length + 2 * padding;
            const int crop = padding + run.shift;
            std::vector<float> weight(len), summed((size_t)n_stems * plane);
            if (opt.should_cancel && opt.should_cancel()) throw Cancelled();
            for (int start : run.plan.starts) {
                const int length = std::min(chunk_size, padded_length - start);
                const int end = start + length;
                const int from = std::max(start, crop), to = std::min(end, crop + len);
                if (to > from) {
                    const bool reflect_tail = config_.extend_edges && length > chunk_size / 2;
                    for (int c = 0; c < channels; ++c) {
                        for (int t = 0; t < chunk_size; ++t) {
                            const int i = reflect_index(t, length);
                            if (t >= length && !reflect_tail) {
                                chunk[c * chunk_size + t] = 0;
                            } else {
                                const int src = reflect_index(start + i - padding, song_length) - run.shift;
                                chunk[c * chunk_size + t] = src >= 0 ? mix[(size_t)c * len + src] : 0.f;
                            }
                        }
                    }
                    const auto estimates = network.chunk(chunk, length, passes_);
                    for (int t = from; t < to; ++t) {
                        const float w = chunk_weight(t - start, length, start == 0, end == padded_length, step);
                        weight[t - crop] += w;
                        for (int sc = 0; sc < n_stems * channels; ++sc)
                            summed[(size_t)sc * len + t - crop] += w * estimates[(size_t)sc * chunk_size + t - start];
                    }
                }
                ++done;
                if (opt.progress) opt.progress(done, (int)total);
            }
            for (int sc = 0; sc < n_stems * channels; ++sc)
                for (int i = 0; i < len; ++i)
                    result[(size_t)sc * len + i] += summed[(size_t)sc * len + i] / (weight[i] * runs.size());
        }
        if (config_.residual) {
            for (size_t i = 0; i < plane; ++i) {
                float predicted = 0.f;
                for (int s = 0; s < n_stems; ++s) predicted += result[s * plane + i];
                result[n_stems * plane + i] = mix[i] - predicted;
            }
        }
        return result;
    }
};

} // namespace

std::unique_ptr<Separator> load_stem_fission(const std::string& path, const char* device, int threads) {
    return std::make_unique<StemFission>(path, device, threads);
}

} // namespace st
