// Copyright 2025 The Zimtohrli Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
// Adapted from google/zimtohrli bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94 by way
// of torchzimtohrli's _resonator.py, _filterbank.py and _alignment.py.
//
// Benchmark prototype of the CPU forward stages that the package runs as Python
// loops. It is not part of the installed package. Each function performs the
// package's binary32 and binary64 operations in the package's order, so that
// its outputs are bit-identical. Build without -ffast-math and with
// -ffp-contract=off. Vector width then changes speed only.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {

constexpr int kBands = 128;
constexpr int kBlock = 564;
constexpr int kTaps = 32;

template <class F>
void parallel(int64_t count, int threads, F body) {
  int64_t used = std::max<int64_t>(1, std::min<int64_t>(threads, count));
  std::vector<std::thread> workers;
  for (int64_t t = 1; t < used; ++t)
    workers.emplace_back([=] { for (int64_t i = t; i < count; i += used) body(i); });
  for (int64_t i = 0; i < count; i += used) body(i);
  for (auto& w : workers) w.join();
}

typedef float float4 __attribute__((vector_size(16)));
typedef float float8 __attribute__((vector_size(32)));
typedef double wide4 __attribute__((vector_size(32)));

// _dot32: eight lanes, then four, two and one, in the package's order.
inline float dot32(const float* x, const float* taps) {
  float8 sum, t;
  std::memcpy(&sum, x, sizeof sum);
  std::memcpy(&t, taps, sizeof t);
  sum *= t;
  for (int i = 8; i < kTaps; i += 8) {
    float8 window;
    std::memcpy(&window, x + i, sizeof window);
    std::memcpy(&t, taps + i, sizeof t);
    sum += window * t;
  }
  float4 quad = __builtin_shufflevector(sum, sum, 0, 1, 2, 3) +
                __builtin_shufflevector(sum, sum, 4, 5, 6, 7);
  return (quad[0] + quad[2]) + (quad[1] + quad[3]);
}

// Squared norms of CELLS differences between one reference frame and successive
// estimate frames. Each cell keeps four running totals of every fourth bin.
template <int CELLS>
inline void cell_norms(const float* x, const float* y, int64_t bins, double* out) {
  wide4 total[CELLS] = {};
  for (int64_t k = 0; k < bins; k += 4) {
    float4 u;
    std::memcpy(&u, x + k, sizeof u);
    for (int i = 0; i < CELLS; ++i) {
      float4 v;
      std::memcpy(&v, y + i * bins + k, sizeof v);
      wide4 d = __builtin_convertvector(u - v, wide4);
      total[i] += d * d;
    }
  }
  for (int i = 0; i < CELLS; ++i)
    out[i] = (total[i][0] + total[i][2]) + (total[i][1] + total[i][3]);
}

// torch.addcmul(a, b, c). PyTorch's AVX2 and AVX-512 kernels fuse the
// multiply with the add, and its scalar kernel does not. FUSED follows the
// kernel that PyTorch selects in this process.
template <bool FUSED>
inline float addcmul(float a, float b, float c) {
  if constexpr (FUSED) return std::fma(b, c, a);
  return a + b * c;
}

struct Lane {
  float first[2][kBands], second[2][kBands], third[2][kBands];
  float current[kBands], pending[kBands];
};

// Consume at most one block of one lane. phase is [samples, real/imaginary, band].
// One accumulator update of one band. Returns the new third accumulator.
template <bool FUSED>
inline float cascade(float& first, float& second, float& third, float decay, float phase,
                     float sample) {
  float decayed = first * decay;
  float middle = addcmul<FUSED>(decayed, second, decay);
  float last = addcmul<FUSED>(middle, third, decay);
  first = addcmul<FUSED>(decayed, phase, sample);
  second = middle;
  third = last;
  return last;
}

template <bool FUSED>
void energy_block(Lane& state, const float* in, const float* phase, const float* decay,
                  const float* weight, const float* complement, int count) {
  alignas(64) Lane s = state;
  for (int n = 0; n < count; ++n) {
    const float sample = in[n], w = weight[n], c = complement[n];
    const float* rotation = phase + n * 2 * kBands;
#pragma GCC ivdep
    for (int b = 0; b < kBands; ++b) {
      float x = cascade<FUSED>(s.first[0][b], s.second[0][b], s.third[0][b], decay[b],
                               rotation[b], sample);
      float y = cascade<FUSED>(s.first[1][b], s.second[1][b], s.third[1][b], decay[b],
                               rotation[kBands + b], sample);
      float e = addcmul<FUSED>(y * y, x, x);
      s.current[b] = addcmul<FUSED>(s.current[b], w, e);
      s.pending[b] = addcmul<FUSED>(s.pending[b], c, e);
    }
  }
  state = s;
}

// A run of lanes that shares one phase table, rebuilt block by block.
template <bool FUSED>
void energy_lanes(const float* drive, const float* decay, const float* gain,
                  const float* cosine, const float* negative_sine, const float* weight,
                  const float* complement, int64_t samples, int64_t begin, int64_t end,
                  float* energy) {
  const int64_t frames = (samples + kBlock - 1) / kBlock;
  std::vector<float> phase(kBlock * 2 * kBands);
  std::vector<Lane> states(end - begin, Lane{});
  float re[kBands], im[kBands];
  for (int b = 0; b < kBands; ++b) re[b] = gain[b], im[b] = 0.0f;
  for (int64_t frame = 0; frame < frames; ++frame) {
    const int64_t base = frame * kBlock;
    const int count = static_cast<int>(std::min<int64_t>(kBlock, samples - base));
    for (int n = 0; n < count; ++n) {
      float* row = &phase[n * 2 * kBands];
#pragma GCC ivdep
      for (int b = 0; b < kBands; ++b) {
        row[b] = re[b];
        row[kBands + b] = im[b];
        float sine = -negative_sine[b];
        float new_re = cosine[b] * re[b] + sine * im[b];
        float new_im = cosine[b] * im[b] + negative_sine[b] * re[b];
        re[b] = new_re;
        im[b] = new_im;
      }
    }
    for (int64_t lane = begin; lane < end; ++lane) {
      Lane& s = states[lane - begin];
      energy_block<FUSED>(s, drive + lane * samples + base, phase.data(), decay, weight,
                          complement, count);
      float* out = energy + (lane * frames + frame) * kBands;
      // A full block emits its frame. A final partial frame absorbs its overlap.
      for (int b = 0; b < kBands; ++b) {
        out[b] = count == kBlock ? s.current[b] : s.current[b] + s.pending[b];
        s.current[b] = s.pending[b];
        s.pending[b] = 0.0f;
      }
    }
    if (count == kBlock) {
      for (int b = 0; b < kBands; ++b) {
        float norm = std::sqrt(re[b] * re[b] + im[b] * im[b]);
        float scale = gain[b] / norm;
        re[b] = re[b] * scale;
        im[b] = im[b] * scale;
      }
    }
  }
}

}  // namespace

extern "C" {

// waveforms and drive are [lanes, samples]. kernels is the [2, 32] tap table.
void zt_drive(const float* waveforms, const float* kernels, float mul0, float mul1,
              int64_t lanes, int64_t samples, float* drive, int threads) {
  parallel(lanes, threads, [=](int64_t lane) {
    std::vector<float> padded(samples + kTaps - 1, 0.0f);
    std::copy_n(waveforms + lane * samples, samples, padded.begin());
    float x = 0.0f, y = 0.0f;
    float* out = drive + lane * samples;
    for (int64_t i = 0; i < samples; ++i) {
      float excitation = dot32(&padded[i], kernels);
      float linear = dot32(&padded[i], kernels + kTaps);
      x = (mul0 * x + mul1 * y) + excitation;
      y = y + x;
      out[i] = x + linear;
    }
  });
}

// drive is [lanes, samples] and energy [lanes, frames, 128], where frames is
// ceil(samples / 564). The coefficients are those of _coefficients().
void zt_energy(const float* drive, const float* decay, const float* gain,
               const float* cosine, const float* negative_sine, const float* weight,
               const float* complement, int64_t lanes, int64_t samples, float* energy,
               int fused, int threads) {
  const int64_t groups = std::max<int64_t>(1, std::min<int64_t>(threads, lanes));
  parallel(groups, threads, [=](int64_t group) {
    (fused ? energy_lanes<true> : energy_lanes<false>)(
        drive, decay, gain, cosine, negative_sine, weight, complement, samples,
        lanes * group / groups, lanes * (group + 1) / groups, energy);
  });
}

// _TrailingSum.forward: a left-to-right binary32 prefix sum over axis 1 or 2 of
// [lanes, steps, bins], then the difference of two prefixes.
void zt_trailing(const float* values, int64_t lanes, int64_t steps, int64_t bins, int axis,
                 int64_t width, float* out, int threads) {
  parallel(lanes, threads, [=](int64_t lane) {
    // [outer, size, inner] around the summed axis.
    const int64_t outer = axis == 1 ? 1 : steps, size = axis == 1 ? steps : bins;
    const int64_t inner = axis == 1 ? bins : 1;
    const float* in = values + lane * steps * bins;
    float* result = out + lane * steps * bins;
    std::vector<float> prefix(size * inner);
    for (int64_t o = 0; o < outer; ++o) {
      const float* x = in + o * size * inner;
      float* y = result + o * size * inner;
      std::copy_n(x, inner, prefix.data());
      for (int64_t i = inner; i < size * inner; ++i) prefix[i] = prefix[i - inner] + x[i];
      const int64_t head = std::min(width, size) * inner;
      std::copy_n(prefix.data(), head, y);
      for (int64_t i = head; i < size * inner; ++i) y[i] = prefix[i] - prefix[i - width * inner];
    }
  });
}

// reference and estimate are [lanes, rows|cols, bins] with bins a multiple of
// four. paths is [lanes, capacity, 2], zero filled, with capacity
// rows + cols - 1 or more. lengths is [lanes].
void zt_align(const float* reference, const float* estimate, int64_t lanes, int64_t rows,
              int64_t cols, int64_t bins, double power, double discount, int64_t capacity,
              int64_t* paths, int64_t* lengths, int threads) {
  // Lanes run in parallel. Spare threads split the rows of the local costs.
  const int inner = static_cast<int>(std::max<int64_t>(1, threads / lanes));
  parallel(lanes, threads, [=](int64_t lane) {
    const float* a = reference + lane * rows * bins;
    const float* b = estimate + lane * cols * bins;
    int64_t* path = paths + lane * capacity * 2;
    std::vector<double> cost(rows * cols, DBL_MAX);
    cost[0] = 0.0;
    // Powered squared norms. Four running totals take every fourth bin.
    parallel(rows - 1, inner, [&](int64_t row) {
      const int64_t r = row + 1;
      const float* x = a + r * bins;
      double* out = &cost[r * cols];
      int64_t c = 1;
      // Eight cells at a time hide the latency of each running sum.
      for (; c + 8 <= cols; c += 8) cell_norms<8>(x, b + c * bins, bins, out + c);
      for (; c < cols; ++c) cell_norms<1>(x, b + c * bins, bins, out + c);
      for (c = 1; c < cols; ++c) out[c] = std::pow(out[c], power);
    });
    // Accumulate in place.
    for (int64_t r = 1; r < rows; ++r) {
      for (int64_t c = 1; c < cols; ++c) {
        double local = cost[r * cols + c];
        double diagonal = cost[(r - 1) * cols + c - 1] + discount * local;
        double axial = std::min(cost[(r - 1) * cols + c], cost[r * cols + c - 1]);
        cost[r * cols + c] = std::min(diagonal, axial + local);
      }
    }
    int64_t i = 0, j = 0, count = 1;
    while (i < rows - 1 && j < cols - 1) {
      double diagonal = cost[(i + 1) * cols + j + 1];
      double down = cost[(i + 1) * cols + j];
      double right = cost[i * cols + j + 1];
      bool down_only = down < diagonal && down <= right;
      bool right_only = right < diagonal && right < down;
      i += !right_only;
      j += !down_only;
      path[2 * count] = i;
      path[2 * count + 1] = j;
      ++count;
    }
    lengths[lane] = count;
  });
}

}  // extern "C"
