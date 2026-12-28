// Copyright 2025 The Zimtohrli Authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
// The sample loops of _resonator._replay and _filterbank._process, operation for operation, for
// one lane. _cpu_loops.py loads them. Compile with -ffp-contract=off: only MULADD may round once.
#include <math.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif
#if defined(__x86_64__)
#define FUSED EXPORT __attribute__((target("avx2,fma")))
#else
#define FUSED EXPORT
#endif
enum { BANDS = 128, BLOCK = 564 };

EXPORT void resonate(const float *restrict drive, long long samples, float m0, float m1,
                     float *restrict state, float *restrict out) {
  float x = state[0], y = state[1];
  for (long long t = 0; t < samples; t++) {
    x = (m0 * x + m1 * y) + drive[t];
    y = y + x;
    out[t] = x;
  }
  state[0] = x;
  state[1] = y;
}

// drive [samples] -> out [frames, BANDS]. PyTorch's addcmul(a, x, y) rounds once or twice, depending
// on the processor, so we compile the loop both ways.
#define BANK                                                                                     \
  float real[BANDS], imag[BANDS], current[BANDS] = {0}, pending[BANDS] = {0};                    \
  float first[2][BANDS] = {{0}}, second[2][BANDS] = {{0}}, third[2][BANDS] = {{0}};              \
  for (int i = 0; i < BANDS; i++) real[i] = gain[i], imag[i] = 0;                                \
  int offset = 0;                                                                                \
  for (long long t = 0; t < samples; t++) {                                                      \
    const float sample = drive[t], w = weight[offset], v = complement[offset];                   \
    for (int i = 0; i < BANDS; i++) {                                                            \
      const float g = decay[i], re = real[i], im = imag[i];                                      \
      const float x = first[0][i] * g, y = first[1][i] * g;                                      \
      second[0][i] = MULADD(x, second[0][i], g);                                                 \
      second[1][i] = MULADD(y, second[1][i], g);                                                 \
      third[0][i] = MULADD(second[0][i], third[0][i], g);                                        \
      third[1][i] = MULADD(second[1][i], third[1][i], g);                                        \
      first[0][i] = MULADD(x, re, sample);                                                       \
      first[1][i] = MULADD(y, im, sample);                                                       \
      real[i] = cosine[i] * re + -negative_sine[i] * im;                                         \
      imag[i] = cosine[i] * im + negative_sine[i] * re;                                          \
      const float energy = MULADD(third[1][i] * third[1][i], third[0][i], third[0][i]);          \
      current[i] = MULADD(current[i], w, energy);                                                \
      pending[i] = MULADD(pending[i], v, energy);                                                \
    }                                                                                            \
    if (++offset == BLOCK) {                                                                     \
      memcpy(out, current, sizeof current);                                                      \
      memcpy(current, pending, sizeof current);                                                  \
      memset(pending, 0, sizeof pending);                                                        \
      out += BANDS;                                                                              \
      offset = 0;                                                                                \
      for (int i = 0; i < BANDS; i++) {                                                          \
        const float scale = gain[i] / sqrtf(real[i] * real[i] + imag[i] * imag[i]);              \
        real[i] *= scale;                                                                        \
        imag[i] *= scale;                                                                        \
      }                                                                                          \
    }                                                                                            \
  }                                                                                              \
  if (offset)                                                                                    \
    for (int i = 0; i < BANDS; i++) out[i] = current[i] + pending[i];

#define ARGUMENTS                                                                                \
  const float *restrict drive, long long samples, const float *restrict decay,                   \
      const float *restrict gain, const float *restrict cosine,                                  \
      const float *restrict negative_sine, const float *restrict weight,                         \
      const float *restrict complement, float *restrict out

#define MULADD(a, x, y) ((a) + (x) * (y))
EXPORT void bank_two_roundings(ARGUMENTS) { BANK }
#undef MULADD
#define MULADD(a, x, y) __builtin_fmaf((x), (y), (a))
FUSED void bank_one_rounding(ARGUMENTS) { BANK }

EXPORT void muladd_two_roundings(const float *a, const float *x, const float *y, long long n, float *out) {
  for (long long i = 0; i < n; i++) out[i] = a[i] + x[i] * y[i];
}
FUSED void muladd_one_rounding(const float *a, const float *x, const float *y, long long n, float *out) {
  for (long long i = 0; i < n; i++) out[i] = MULADD(a[i], x[i], y[i]);
}
