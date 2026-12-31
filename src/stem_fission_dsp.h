// Inference port of Meta Stem Fission (MIT). See docs/licenses/stem-fission.txt.
#pragma once

#include "stft.h"

#include <algorithm>
#include <array>
#include <numeric>

namespace st::fission {

constexpr int rate = 44100;
constexpr int channels = 2;
constexpr int chunk_size = 8 * rate;
constexpr int hop = 441;
constexpr int fft_size = 2048;
constexpr int bins = fft_size / 2 + 1;
constexpr int chunk_frames = chunk_size / hop + 1;
constexpr int mel_fft = 1024;
constexpr int mel_hop = 240;
constexpr int mel_bins = 128;
constexpr int patch_frames = 4;
constexpr int patch_bins = 16;
constexpr int patches = mel_bins / patch_bins;
constexpr int feature_dim = patches * 128;

// The encoder uses torchaudio's default Hann-windowed sinc (width 6, rolloff .99).
// At 44.1 -> 24 kHz there are 80 distinct fractional phases.
inline std::vector<float> encoder_resample(const std::vector<float>& mono) {
    static constexpr int input = 147, output = 80;
    static constexpr double cutoff = 0.99 * output / input;
    static constexpr int radius = 12; // ceil(6 / cutoff)
    static const auto kernel = [] {
        std::array<std::array<float, 2 * radius + 1>, output> table{};
        for (int p = 0; p < output; ++p) {
            for (int j = -radius; j <= radius; ++j) {
                const double t = (j - (double)p / output) * cutoff;
                if (std::abs(t) >= 6) continue;
                const double a = M_PI * t;
                const double window = std::cos(a / 12);
                table[p][j + radius] = (float)(cutoff * window * window * (a == 0 ? 1.0 : std::sin(a) / a));
            }
        }
        return table;
    }();
    const int n = (int)mono.size();
    const int count = (n * output + input - 1) / input;
    std::vector<float> result(std::max(count, patch_frames * mel_hop));
    for (int i = 0; i < count; ++i) {
        const int pos = i * input / output;
        const auto& coeff = kernel[i * input % output];
        float value = 0;
        for (int j = std::max(-radius, -pos); j <= std::min(radius, n - 1 - pos); ++j)
            value += mono[pos + j] * coeff[j + radius];
        result[i] = value;
    }
    return result;
}

// Slaney-scaled and area-normalized triangular filters, matching torchaudio.
inline std::vector<float> log_mel(const std::vector<float>& mono, int& steps) {
    static const auto filters = [] {
        constexpr double logstep = 0.06875177742094912; // log(6.4) / 27
        const double max_mel = 15 + std::log(12.0) / logstep;
        std::array<double, mel_bins + 2> edge{};
        for (int i = 0; i < (int)edge.size(); ++i) {
            const double mel = i * max_mel / (mel_bins + 1);
            edge[i] = mel < 15 ? mel * (200.0 / 3) : 1000 * std::exp(logstep * (mel - 15));
        }
        std::array<std::vector<std::pair<int, float>>, mel_bins> bank;
        for (int m = 0; m < mel_bins; ++m) {
            for (int f = 0; f <= mel_fft / 2; ++f) {
                const double hz = f * 24000.0 / mel_fft;
                const double v = std::min((hz - edge[m]) / (edge[m + 1] - edge[m]),
                                          (edge[m + 2] - hz) / (edge[m + 2] - edge[m + 1]));
                if (v > 0) bank[m].emplace_back(f, (float)(v * 2 / (edge[m + 2] - edge[m])));
            }
        }
        return bank;
    }();

    const auto audio = encoder_resample(mono);
    const int padding = (mel_fft - mel_hop) / 2;
    const auto padded = reflect_pad(audio.data(), (int)audio.size(), padding, padding);
    static const FFT fft(mel_fft);
    static const auto window = hann_periodic(mel_fft);
    steps = (int)audio.size() / (mel_hop * patch_frames);
    std::vector<float> result(steps * patch_frames * mel_bins);
    std::vector<cplx> data(mel_fft);
    for (int t = 0; t < steps * patch_frames; ++t) {
        for (int i = 0; i < mel_fft; ++i) data[i] = padded[t * mel_hop + i] * window[i];
        fft.run(data, false);
        std::array<float, mel_fft / 2 + 1> magnitude;
        for (int i = 0; i <= mel_fft / 2; ++i) magnitude[i] = (float)std::sqrt(std::norm(data[i]) + 1e-9);
        for (int m = 0; m < mel_bins; ++m) {
            float mel = 0;
            for (const auto& [f, w] : filters[m]) mel += magnitude[f] * w;
            result[t * mel_bins + m] = (std::log(std::max(mel, 1e-5f)) - (-4.089994845986366f)) / 2.0242277159094813f;
        }
    }
    return result;
}

struct ChunkPlan {
    int padding = 0;
    std::vector<int> starts;
};

inline ChunkPlan plan_chunks(int samples, int step, bool extend) {
    ChunkPlan plan;
    const int margin = chunk_size - step;
    if (extend) {
        plan.padding = samples > 2 * margin ? margin : 0;
        for (int64_t start = 0; start < (int64_t)plan.padding + samples; start += step)
            plan.starts.push_back((int)start);
    } else {
        const int last = std::max(0, samples - chunk_size);
        for (int64_t start = 0; start < last; start += step) plan.starts.push_back((int)start);
        plan.starts.push_back(last);
    }
    return plan;
}

inline int reflect_index(int i, int length) {
    if (i < 0) return -i;
    return i < length ? i : 2 * (length - 1) - i;
}

inline float chunk_weight(int i, int length, bool first, bool last, int step) {
    const int fade = std::min(chunk_size / 10, chunk_size - step);
    if (fade <= 1) return 1;
    if (!last && i >= length - fade) return (float)(length - 1 - i) / (fade - 1);
    if (!first && i < fade) return (float)i / (fade - 1);
    return 1;
}

} // namespace st::fission
