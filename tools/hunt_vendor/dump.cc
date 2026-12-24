#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "hwy/detect_targets.h"
#include "hwy/targets.h"
#include "zimt/zimtohrli.h"
using namespace zimtohrli;

extern std::vector<float> hunt_drive, hunt_energy;  // Filled by the instrumented zimtohrli.cc.

static std::vector<float> Read(const std::string& p) {
  std::ifstream in(p, std::ios::binary | std::ios::ate);
  std::vector<float> v(static_cast<size_t>(in.tellg()) / 4);
  in.seekg(0);
  in.read(reinterpret_cast<char*>(v.data()), v.size() * 4);
  return v;
}
static void Write(const std::string& p, const void* d, size_t n) {
  std::ofstream(p, std::ios::binary).write(static_cast<const char*>(d), n);
}
static uint32_t Bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

// spec REF EST OUT: every stage of Zimtohrli::Distance. tail SA SB OUT: DTW and NSIM on given scaled ones.
// Both take triples and print one score per triple.
int main(int argc, char** argv) {
  const std::string mode = argv[1];
  std::fprintf(stderr, "%s\n", hwy::TargetName(HWY_STATIC_TARGET));
  const Zimtohrli z;
  for (int at = 2; at + 2 < argc; at += 3) {
    const std::vector<float> a = Read(argv[at]), b = Read(argv[at + 1]);
    const std::string out = argv[at + 2];
    hunt_drive.clear();
    hunt_energy.clear();
    Spectrogram sa = mode == "spec" ? z.Analyze(a) : Spectrogram(a.size() / 128);
    Spectrogram sb = mode == "spec" ? z.Analyze(b) : Spectrogram(b.size() / 128);
    if (mode == "spec") {
      Write(out + ".drive", hunt_drive.data(), hunt_drive.size() * 4);
      Write(out + ".energy", hunt_energy.data(), hunt_energy.size() * 4);
      Write(out + ".a", sa.values.get(), sa.size() * 4);
      Write(out + ".b", sb.values.get(), sb.size() * 4);
      Zimtohrli::RescaleToMatchEnergy(sa, sb);
      Write(out + ".sa", sa.values.get(), sa.size() * 4);
      Write(out + ".sb", sb.values.get(), sb.size() * 4);
    } else {
      std::memcpy(sa.values.get(), a.data(), a.size() * 4);
      std::memcpy(sb.values.get(), b.data(), b.size() * 4);
    }
    const auto route = DTW(sa, sb);
    std::vector<int64_t> flat;
    for (const auto& [i, j] : route) {
      flat.push_back(i);
      flat.push_back(j);
    }
    Write(out + ".path", flat.data(), flat.size() * 8);
    std::printf("%08x\n", Bits(1 - NSIM(sa, sb, route, 8, 5)));
  }
}
