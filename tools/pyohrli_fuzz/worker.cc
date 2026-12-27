// Persistent Google C++ reference worker for pinned zimtohrli@bca3c9cd.
//
// Calls the unmodified pinned Google C++ zimtohrli library as Pyohrli does
// (without loading Python Pyohrli itself). Replicates Zimtohrli::Distance's
// RescaleToMatchEnergy + DTW + (1 - NSIM) sequence so the exact DTW alignment
// path hash can be emitted alongside the distance, guarded by VERIFY_DISTANCE
// checking bit-exact equality against Zimtohrli::Distance.
//
// IPC contract (line-oriented tab-delimited text over stdin/stdout):
//   Startup: READY\t<hwy_target>\t<hwy_static_hex>\t<hwy_targets_hex>\t<compiler_and_libc>\t<google_commit>
//   Request: PING\t<req_id>
//   Reply:   PONG\t<req_id>
//   Request: EVAL\t<req_id>\t<ref_f32_path>\t<est_f32_path>\t<num_samples>
//   Reply:   OK\t<req_id>\t<dist_f32_hex8>\t<dist_f64_hex16>\t<path_len>\t<path_sha256>\t<num_steps>
//        or  ERR\t<req_id>\t<err_id>\t<single_line_message>
//   Request: VERIFY_DISTANCE\t<req_id>\t<ref_f32_path>\t<est_f32_path>\t<num_samples>
//   Reply:   OK\t<req_id>\t<dist_f32_hex8>\t<dist_f64_hex16>\t<path_len>\t<path_sha256>\t<num_steps>
//        or  ERR\t<req_id>\t<err_id>\t<single_line_message>
//   Request: SPECTRA\t<req_id>\t<ref_f32_path>\t<est_f32_path>\t<ref_steps>\t<est_steps>
//   Reply:   as VERIFY_DISTANCE. The files hold steps x 128 perceptual values.
//   Request: ANALYZE\t<req_id>\t<ref_f32_path>\t<est_f32_path>\t<num_samples>
//   Reply:   as VERIFY_DISTANCE, after writing each clip's perceptual values, in the
//            same layout, to its path with ".spectrogram" added.
//   EVAL, VERIFY_DISTANCE and ANALYZE take an optional sixth field, the estimate's own length.
//   Request: QUIT\t<req_id>
//   Reply:   BYE\t<req_id>
//
// Contains no tolerances, candidate comparisons, or scoring logic beyond
// invoking the unmodified pinned zimtohrli library.

#include "hwy/detect_targets.h"
#include "hwy/targets.h"
#include "zimt/zimtohrli.h"

#if defined(__GLIBC__)
#include <gnu/libc-version.h>
#endif
#include <sys/resource.h>

#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static_assert(HWY_TARGETS == HWY_SSE2,
              "Expected HWY_TARGETS == HWY_SSE2 (-march=x86-64 -DHWY_COMPILE_ONLY_STATIC)");
static_assert(HWY_STATIC_TARGET == HWY_SSE2,
              "Expected HWY_STATIC_TARGET == HWY_SSE2 (-march=x86-64 -DHWY_COMPILE_ONLY_STATIC)");

namespace {

constexpr const char* kGoogleCommit = "bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94";

// Self-contained FIPS 180-4 SHA-256 so the worker has zero external crypto deps
// and produces digests identical to Python hashlib.sha256.
class Sha256 {
 public:
  Sha256() {
    state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  }

  void Update(const uint8_t* data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
      buf_[buf_len_++] = data[i];
      if (buf_len_ == 64) {
        Transform(buf_.data());
        bit_len_ += 512;
        buf_len_ = 0;
      }
    }
  }

  std::string FinalHex() {
    bit_len_ += static_cast<uint64_t>(buf_len_) * 8;
    buf_[buf_len_++] = 0x80u;
    if (buf_len_ > 56) {
      while (buf_len_ < 64) buf_[buf_len_++] = 0;
      Transform(buf_.data());
      buf_len_ = 0;
    }
    while (buf_len_ < 56) buf_[buf_len_++] = 0;
    for (int i = 7; i >= 0; --i) {
      buf_[buf_len_++] = static_cast<uint8_t>((bit_len_ >> (i * 8)) & 0xffu);
    }
    Transform(buf_.data());

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 8; ++i) {
      uint32_t w = state_[i];
      for (int j = 7; j >= 0; --j) {
        out[i * 8 + static_cast<size_t>(j)] = kHex[w & 0xfu];
        w >>= 4;
      }
    }
    return out;
  }

 private:
  static inline uint32_t Rotr(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32 - n));
  }

  void Transform(const uint8_t block[64]) {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };

    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
             (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
             (static_cast<uint32_t>(block[i * 4 + 3]));
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = Rotr(w[i - 15], 7) ^ Rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = Rotr(w[i - 2], 17) ^ Rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = Rotr(e, 6) ^ Rotr(e, 11) ^ Rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t temp1 = h + S1 + ch + kK[i] + w[i];
      uint32_t S0 = Rotr(a, 2) ^ Rotr(a, 13) ^ Rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t temp2 = S0 + maj;
      h = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }
    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
  }

  std::array<uint32_t, 8> state_{};
  std::array<uint8_t, 64> buf_{};
  size_t buf_len_ = 0;
  uint64_t bit_len_ = 0;
};

std::string SanitizeField(const std::string& input) {
  std::string out = input;
  for (char& ch : out) {
    if (ch == '\r' || ch == '\n' || ch == '\t') {
      ch = ' ';
    }
  }
  return out;
}

std::string Float32ToHex(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  char buf[16];
  std::snprintf(buf, sizeof(buf), "%08x", bits);
  return std::string(buf);
}

std::string Float64ToHex(double value) {
  uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(bits));
  return std::string(buf);
}

std::string HashPath(const std::vector<std::pair<size_t, size_t>>& route) {
  Sha256 sha;
  uint8_t pair_bytes[8];
  for (const auto& [a, b] : route) {
    uint32_t ua = static_cast<uint32_t>(a);
    uint32_t ub = static_cast<uint32_t>(b);
    pair_bytes[0] = static_cast<uint8_t>(ua & 0xffu);
    pair_bytes[1] = static_cast<uint8_t>((ua >> 8) & 0xffu);
    pair_bytes[2] = static_cast<uint8_t>((ua >> 16) & 0xffu);
    pair_bytes[3] = static_cast<uint8_t>((ua >> 24) & 0xffu);
    pair_bytes[4] = static_cast<uint8_t>(ub & 0xffu);
    pair_bytes[5] = static_cast<uint8_t>((ub >> 8) & 0xffu);
    pair_bytes[6] = static_cast<uint8_t>((ub >> 16) & 0xffu);
    pair_bytes[7] = static_cast<uint8_t>((ub >> 24) & 0xffu);
    sha.Update(pair_bytes, sizeof(pair_bytes));
  }
  return sha.FinalHex();
}

bool ReadFloat32File(const std::string& path, size_t num_samples,
                     std::vector<float>& out, std::string& err) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    err = "Cannot open file: " + path;
    return false;
  }
  const std::streamoff file_size = in.tellg();
  const uint64_t expected_bytes = static_cast<uint64_t>(num_samples) * sizeof(float);
  if (file_size < 0 || static_cast<uint64_t>(file_size) != expected_bytes) {
    std::ostringstream oss;
    oss << "Expected " << expected_bytes << " bytes in " << path << ", got " << file_size;
    err = oss.str();
    return false;
  }
  in.seekg(0, std::ios::beg);
  out.resize(num_samples);
  if (num_samples > 0) {
    in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(expected_bytes));
    if (!in) {
      err = "Short read from file: " + path;
      return false;
    }
  }
  return true;
}

void WriteSpectrogram(const std::string& path, const zimtohrli::Spectrogram& spec) {
  std::ofstream out(path, std::ios::binary);
  const size_t count = spec.num_steps * zimtohrli::kNumRotators;
  if (count > 0) {
    out.write(reinterpret_cast<const char*>(&spec.values[0]), count * sizeof(float));
  }
  if (!out.flush()) {
    throw std::runtime_error("Cannot write " + path);
  }
}

std::vector<std::string> SplitTab(const std::string& line) {
  std::vector<std::string> parts;
  size_t start = 0;
  while (true) {
    size_t pos = line.find('\t', start);
    if (pos == std::string::npos) {
      parts.push_back(line.substr(start));
      break;
    }
    parts.push_back(line.substr(start, pos - start));
    start = pos + 1;
  }
  return parts;
}

bool ApplyRlimitAsMb(uint64_t limit_mb, std::string& err) {
  const uint64_t limit_bytes = limit_mb * 1024ULL * 1024ULL;
  struct rlimit rl {};
  if (getrlimit(RLIMIT_AS, &rl) != 0) {
    err = std::string("getrlimit(RLIMIT_AS) failed: ") + std::strerror(errno);
    return false;
  }
  rlim_t target = static_cast<rlim_t>(limit_bytes);
  if (rl.rlim_max != RLIM_INFINITY && target > rl.rlim_max) {
    target = rl.rlim_max;
  }
  rl.rlim_cur = target;
  if (setrlimit(RLIMIT_AS, &rl) != 0) {
    err = std::string("setrlimit(RLIMIT_AS) failed: ") + std::strerror(errno);
    return false;
  }
  return true;
}

// Hashes this build's own math results. The C library, or a toolchain that links
// its own copies, changes the last bits of Google's scores and can change a path.
uint32_t MathFingerprint() {
  uint32_t hash = 2166136261u;
  for (int i = 0; i < 4096; ++i) {
    // volatile keeps the compiler from folding the calls.
    volatile float small = 0.001f * i, power = 7e5f + 977.0f * i;
    for (float value : {std::cos(small), std::sin(small), std::exp(small), std::log(power)}) {
      uint32_t bits;
      std::memcpy(&bits, &value, sizeof(bits));
      hash = (hash ^ bits) * 16777619u;
    }
  }
  return hash;
}

// Names the compiler, the running C library and its math results.
std::string CompilerVersion() {
  std::ostringstream oss;
#if defined(__clang__)
  oss << "clang-" << __clang_major__ << "." << __clang_minor__ << "." << __clang_patchlevel__;
#elif defined(__GNUC__)
  oss << "gcc-" << __GNUC__ << "." << __GNUC_MINOR__ << "." << __GNUC_PATCHLEVEL__;
#else
  oss << "unknown";
#endif
#if defined(__GLIBC__)
  oss << " glibc-" << gnu_get_libc_version();
#endif
  oss << " math-" << std::hex << std::setw(8) << std::setfill('0') << MathFingerprint();
  return oss.str();
}

bool ParseCount(const std::string& text, size_t& out) {
  char* endptr = nullptr;
  const unsigned long long value = std::strtoull(text.c_str(), &endptr, 10);
  out = static_cast<size_t>(value);
  return endptr != text.c_str() && *endptr == '\0';
}

}  // namespace

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--rlimit-as-mb" && i + 1 < argc) {
      const unsigned long long mb = std::strtoull(argv[++i], nullptr, 10);
      if (mb == 0) {
        std::cerr << "Invalid --rlimit-as-mb value\n";
        return 2;
      }
      std::string err;
      if (!ApplyRlimitAsMb(static_cast<uint64_t>(mb), err)) {
        std::cerr << err << "\n";
        return 2;
      }
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      return 2;
    }
  }

  // Runtime startup assertion matching compile-time static_assert.
  const char* target_name = hwy::TargetName(HWY_STATIC_TARGET);
  if (HWY_STATIC_TARGET != HWY_SSE2 || HWY_TARGETS != HWY_SSE2 ||
      std::strcmp(target_name, "SSE2") != 0) {
    std::cerr << "FATAL: expected HWY_STATIC_TARGET == SSE2, got " << target_name << "\n";
    return 3;
  }

  char static_hex[32];
  char targets_hex[32];
  std::snprintf(static_hex, sizeof(static_hex), "0x%llx",
                static_cast<unsigned long long>(HWY_STATIC_TARGET));
  std::snprintf(targets_hex, sizeof(targets_hex), "0x%llx",
                static_cast<unsigned long long>(HWY_TARGETS));

  std::cout << "READY\t" << target_name << "\t" << static_hex << "\t" << targets_hex
            << "\t" << CompilerVersion() << "\t" << kGoogleCommit << "\n"
            << std::flush;

  std::string line;
  std::vector<float> ref_samples;
  std::vector<float> est_samples;

  while (std::getline(std::cin, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty()) {
      continue;
    }
    const auto parts = SplitTab(line);
    const std::string& cmd = parts[0];
    const std::string req_id = parts.size() >= 2 ? SanitizeField(parts[1]) : "";

    if (cmd == "QUIT") {
      std::cout << "BYE\t" << req_id << "\n" << std::flush;
      break;
    }
    if (cmd == "PING") {
      std::cout << "PONG\t" << req_id << "\n" << std::flush;
      continue;
    }
    if (cmd == "EVAL" || cmd == "VERIFY_DISTANCE" || cmd == "SPECTRA" || cmd == "ANALYZE") {
      const bool spectra = cmd == "SPECTRA";
      if ((parts.size() != 6 && (spectra || parts.size() != 5)) || req_id.empty() || parts[2].empty() || parts[3].empty() ||
          parts[4].empty()) {
        std::cout << "ERR\t" << req_id
                  << "\tprotocol:bad-eval\tExpected EVAL req_id ref_path est_path count [est_count]\n"
                  << std::flush;
        continue;
      }
      size_t ref_count = 0;
      size_t est_count = 0;
      if (!ParseCount(parts[4], ref_count) || !ParseCount(parts.back(), est_count)) {
        std::cout << "ERR\t" << req_id << "\tprotocol:bad-length\tInvalid num_samples\n"
                  << std::flush;
        continue;
      }
      const size_t width = spectra ? zimtohrli::kNumRotators : 1;
      std::string io_err;
      if (!ReadFloat32File(parts[2], ref_count * width, ref_samples, io_err) ||
          !ReadFloat32File(parts[3], est_count * width, est_samples, io_err)) {
        std::cout << "ERR\t" << req_id << "\tworker:io\t" << SanitizeField(io_err) << "\n"
                  << std::flush;
        continue;
      }

      try {
        const zimtohrli::Zimtohrli model;
        const auto load = [&](const std::vector<float>& values, size_t count) {
          return spectra ? zimtohrli::Spectrogram(count, zimtohrli::kNumRotators, values)
                         : model.Analyze(values);
        };
        auto spec_a = load(ref_samples, ref_count);
        auto spec_b = load(est_samples, est_count);
        const size_t num_steps = spec_a.num_steps;
        if (cmd == "ANALYZE") {
          WriteSpectrogram(parts[2] + ".spectrogram", spec_a);
          WriteSpectrogram(parts[3] + ".spectrogram", spec_b);
        }

        float dist = 1.0f;
        std::vector<std::pair<size_t, size_t>> route;
        if (spec_a.num_steps > 0 && spec_b.num_steps > 0) {
          if (cmd != "EVAL") {
            auto spec_a_direct = load(ref_samples, ref_count);
            auto spec_b_direct = load(est_samples, est_count);
            const float direct_dist = model.Distance(spec_a_direct, spec_b_direct);

            model.RescaleToMatchEnergy(spec_a, spec_b);
            route = zimtohrli::DTW(spec_a, spec_b);
            dist = 1 - zimtohrli::NSIM(spec_a, spec_b, route,
                                       model.nsim_step_window, model.nsim_channel_window);
            if (Float32ToHex(direct_dist) != Float32ToHex(dist)) {
              std::cout << "ERR\t" << req_id
                        << "\tworker:distance-mismatch\tDirect Distance="
                        << Float32ToHex(direct_dist) << " decomposed=" << Float32ToHex(dist)
                        << "\n"
                        << std::flush;
              continue;
            }
          } else {
            model.RescaleToMatchEnergy(spec_a, spec_b);
            route = zimtohrli::DTW(spec_a, spec_b);
            dist = 1 - zimtohrli::NSIM(spec_a, spec_b, route,
                                       model.nsim_step_window, model.nsim_channel_window);
          }
        }

        const std::string f32_hex = Float32ToHex(dist);
        const std::string f64_hex = Float64ToHex(static_cast<double>(dist));
        const std::string path_sha = HashPath(route);
        std::cout << "OK\t" << req_id << "\t" << f32_hex << "\t" << f64_hex << "\t"
                  << route.size() << "\t" << path_sha << "\t" << num_steps << "\n"
                  << std::flush;
      } catch (const std::exception& exc) {
        std::cout << "ERR\t" << req_id << "\tworker:exception\t"
                  << SanitizeField(exc.what()) << "\n"
                  << std::flush;
      }
      continue;
    }

    std::cout << "ERR\t" << req_id << "\tprotocol:unknown-command\t" << SanitizeField(cmd)
              << "\n"
              << std::flush;
  }
  return 0;
}
