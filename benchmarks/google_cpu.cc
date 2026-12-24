// Times pinned Google Zimtohrli (bca3c9cd) on two raw float32 files, as
// Pyohrli.distance does: analyze both signals, then take their distance.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

#include "zimt/zimtohrli.h"

static std::vector<float> Read(const char* path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) std::exit(2);
  std::vector<float> out(static_cast<size_t>(in.tellg()) / sizeof(float));
  in.seekg(0);
  in.read(reinterpret_cast<char*>(out.data()), out.size() * sizeof(float));
  return out;
}

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  const std::vector<float> reference = Read(argv[1]), estimate = Read(argv[2]);
  const int repeats = std::atoi(argv[3]);
  const zimtohrli::Zimtohrli model;
  float distance = 0;
  for (int i = -1; i < repeats; ++i) {
    const auto start = std::chrono::steady_clock::now();
    auto a = model.Analyze(reference);
    auto b = model.Analyze(estimate);
    distance = model.Distance(a, b);
    const std::chrono::duration<double, std::milli> ms =
        std::chrono::steady_clock::now() - start;
    if (i >= 0) std::printf("%.4f\n", ms.count());
  }
  std::printf("distance %.9g\n", distance);
}
