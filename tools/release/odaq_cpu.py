# /// script
# requires-python = ">=3.11"
# dependencies = ["modal==1.7.0"]
# ///
"""Stage 2a: Full 210-trial ODAQ (Google SSE2 + 2x Torch CPU), 129 synthetic controls, resonator/energy, signs-96.

A copy of the 0.9.9 script for the release after it. We score each CPU repeat in parts side by side,
and Google's two complete passes run at the same time. Its answers end with the worker."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if sys.argv[1:] != ["--run"]:
    sys.exit("This rents a Modal worker. Pass --run to start.")
import modal

TORCH_COMMIT = os.environ["TORCH_SHA"]
VERIFIER_COMMIT = os.environ["DATED_SHA"]
assert all(len(c) == 40 and not set(c) - set("0123456789abcdef") for c in (TORCH_COMMIT, VERIFIER_COMMIT))
REG_SHA256 = os.environ["REG_SHA256"]
assert os.environ["MODAL_PROFILE"]
VERSION = os.environ["VERSION"]
# The reviewed torchzimtohrli commit whose tools/verification we run. It must hold odaq_split.py.
OBSERVER_COMMIT = os.environ["OBSERVER_SHA"]
assert len(OBSERVER_COMMIT) == 40 and not set(OBSERVER_COMMIT) - set("0123456789abcdef")
CORES = int(os.environ.get("CORES", "16"))
assert 4 <= CORES <= 32
MEMORY_MIB = CORES * 3072  # 2 GiB for each of our processes, and room for Google's two.
ODAQ_COMMIT = "64f2f2e7f8bc43a788d534a6c95a1372eacccf3b"
ODAQ_MANIFEST_PIN = "42ad571d4e6d04da2bc067e900d860efbe989fd999d06a306703d695ffc5ab6d"
COLLECTION_URL = "https://raw.githubusercontent.com/turian/torchzimtohrli/5fbaf1bf30a3ecb42384e8ad6705c1fd4fd935ae/benchmarks/odaq_collection.py"
COLLECTION_SHA256 = "6fe39832b43b94cf38b684eff626a6ca160ee06c7a556dcda8b301aed2a690a6"

HERE = Path(__file__).resolve().parent

WORKER_SCRIPT = r'''
set -euo pipefail
umask 077

ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }
# Background chains. We start one with `chain NAME FUNCTION &` and join them all with `join NAME PID ...`.
chain() { set -euo pipefail; echo "CHAIN_START $1 $(ts)"; "$2"; echo "CHAIN_END $1 $(ts)"; }
# Wait for every chain. The first failure stops the run at once, also while another chain still works.
join() {
  local names=() pids=() i code left
  while [ $# -gt 0 ]; do names+=("$1"); pids+=("$2"); shift 2; done
  left=${#pids[@]}
  while [ "$left" -gt 0 ]; do
    for i in "${!pids[@]}"; do
      if [ -z "${pids[$i]}" ] || kill -0 "${pids[$i]}" 2>/dev/null; then continue; fi
      code=0; wait "${pids[$i]}" || code=$?
      cat "/tmp/chain.${names[$i]}.log"
      # A chain that ended early without an error code is a failure too.
      if [ "$code" != 0 ] || ! grep -q "^CHAIN_END ${names[$i]} " "/tmp/chain.${names[$i]}.log"; then
        echo "CHAIN_FAILED ${names[$i]} exit $code"; exit 1
      fi
      pids[$i]=; left=$((left - 1))
    done
    if [ "$left" -gt 0 ]; then sleep 1; fi
  done
}
echo "STAGE2A_START $(ts)"

export PATH="/usr/local/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
ln -sf /usr/bin/gcc-14 /usr/local/bin/cc
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# Verify exact wheel digest
ACTUAL_WHEEL_SHA=$(sha256sum /inputs/wheel.whl | cut -d' ' -f1)
test "$ACTUAL_WHEEL_SHA" = "$WHEEL_SHA256"
echo "WHEEL_VERIFIED=$ACTUAL_WHEEL_SHA"

# Verify pinned Ubuntu 24.04 ffmpeg
echo 'ed16af623947494a72e284b6eb8ff225f2da22b38b5d5069c2fd4b4ba3384e41  /usr/bin/ffmpeg' | sha256sum -c -
test "$(readlink -f "$(command -v ffmpeg)")" = /usr/bin/ffmpeg
echo "GCC_VERSION=$(g++ --version | head -n1)"

mkdir -p /tmp/work
git clone --quiet https://github.com/turian/verifyzimtohrli.git /tmp/work/verifyzimtohrli
git -C /tmp/work/verifyzimtohrli checkout --quiet "$VERIFIER_COMMIT"
git clone --quiet https://github.com/turian/torchzimtohrli.git /tmp/work/torchzimtohrli
git -C /tmp/work/torchzimtohrli checkout --quiet "$TORCH_COMMIT"

# Build verifyzimtohrli binaries
cd /tmp/work/verifyzimtohrli
# Optimized tools decode and check the recordings faster, which repays the longer build.
# We keep the overflow checks and assertions of a debug build.
export CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS=true CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS=true
cargo build --release --locked --bin wav-guard --bin check_stage --bin build_reference --bin budgets --bin odaq --bin synthetic --bin controls --bin energy --bin resonator --bin native_repeat

# 1. Stage ODAQ from turian/ODAQ-Collection@64f2f2e7
T_ODAQ_STAGE_S=$(ts); S_ODAQ_STAGE_S=$(date +%s.%N)
mkdir -p /tmp/odaq-work
cd /tmp/odaq-work
export ZIMT_WAV_GUARD=/tmp/work/verifyzimtohrli/target/release/wav-guard ZIMT_CHECK_STAGE=/tmp/work/verifyzimtohrli/target/release/check_stage
test -x "$ZIMT_WAV_GUARD" && test -x "$ZIMT_CHECK_STAGE"
trap 'echo "failed at worker line $LINENO"; if [ -e stage.stderr ]; then grep -oE "(WAV ingestion guard rejected ODAQ input|strict WAV decode rejected ODAQ audio|ODAQ (manifest SHA-256|decoder receipt|decoder SHA-256) mismatch|ODAQ stage PCM check failed|[A-Za-z]+Error:)" stage.stderr | tail -4; fi' ERR
curl --proto '=https' --proto-redir '=https' -fsSL -o collection.py "$COLLECTION_URL"
echo "${COLLECTION_SHA256}  collection.py" | sha256sum -c -
python3 -I /tmp/work/verifyzimtohrli/adapters/odaq/stage.py --decoder-pin > decoder.sha256 2>stage.stderr
python3 -I collection.py --decoder-sha256 "$(cat decoder.sha256)" -- \
  "$ODAQ_COMMIT" /tmp/work/verifyzimtohrli/adapters/odaq/stage.py odaq 2>>stage.stderr
python3 -I /tmp/work/verifyzimtohrli/adapters/odaq/stage.py --verify-receipt odaq \
  --decoder-sha256 "$(cat decoder.sha256)" --manifest-sha256 "$ODAQ_MANIFEST_PIN" 2>>stage.stderr
S_ODAQ_STAGE_E=$(date +%s.%N); T_ODAQ_STAGE_E=$(ts)
echo "ODAQ_STAGED manifest=${ODAQ_MANIFEST_PIN} elapsed=$(python3 -c "print(round(${S_ODAQ_STAGE_E}-${S_ODAQ_STAGE_S},2))")"

# 2. Build & seal pinned Google SSE2 reference (gcc 14.2.0)
T_GOOGLE_BUILD_S=$(ts); S_GOOGLE_BUILD_S=$(date +%s.%N)
cd /tmp/work/verifyzimtohrli
python3 - <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, "/tmp/work/verifyzimtohrli/adapters/reference")
import stage
stage.stage(Path("/stage"))
PY
ln -s /tmp/work/verifyzimtohrli/adapters/reference /adapter
ln -s /tmp/work/verifyzimtohrli/provenance/source.json /source.json
ln -s /tmp/work/verifyzimtohrli/fixtures/alignment /alignment
ln -s /tmp/work/verifyzimtohrli/fixtures/filter /filter
ln -s /tmp/work/verifyzimtohrli/fixtures/synthetic/v1.json /inventory.json
ln -s /tmp/odaq-work/odaq /odaq

/tmp/work/verifyzimtohrli/target/release/synthetic export /tmp/inputs
ln -s /tmp/inputs /fixtures

(cd /stage && CXXFLAGS="-O3 -march=x86-64 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC" /tmp/work/verifyzimtohrli/target/release/build_reference)
S_GOOGLE_BUILD_E=$(date +%s.%N); T_GOOGLE_BUILD_E=$(ts)
echo "GOOGLE_BUILT elapsed=$(python3 -c "print(round(${S_GOOGLE_BUILD_E}-${S_GOOGLE_BUILD_S},2))")"

# 3. Google SSE2 210-trial ODAQ (2x repeat) + 2x 129-pair synthetic controls
T_GOOGLE_RUN_S=$(ts); S_GOOGLE_RUN_S=$(date +%s.%N)
/stage/python/bin/python3.13 -I -B /adapter/observe.py /fixtures > /stage/first.json
/stage/python/bin/python3.13 -I -B /adapter/observe.py /fixtures > /stage/fixtures.json
/stage/python/bin/python3.13 -I -B /adapter/observe.py > /stage/smoke.json
NATIVE_REPEAT=$(/tmp/work/verifyzimtohrli/target/release/native_repeat --allow-non-hosted-baseline /stage /tmp/inputs)
echo "NATIVE_REPEAT=$NATIVE_REPEAT"

# Google's two complete passes, in two processes while we score below.
google_pass() { /stage/python/bin/python3.13 -I -B /adapter/observe.py --odaq "$ODAQ_MANIFEST_PIN" > "$1"; }
google_first() { google_pass /tmp/google.json; }
google_second() { google_pass /tmp/google.repeat.json; }
chain google_first google_first > /tmp/chain.google_first.log 2>&1 & GOOGLE_FIRST=$!
chain google_second google_second > /tmp/chain.google_second.log 2>&1 & GOOGLE_SECOND=$!
S_GOOGLE_RUN_E=$(date +%s.%N); T_GOOGLE_RUN_E=$(ts)
echo "GOOGLE_RUN elapsed=$(python3 -c "print(round(${S_GOOGLE_RUN_E}-${S_GOOGLE_RUN_S},2))")"

# 4. Install exact retained wheel in clean isolated Python 3.13.18 venv outside checkouts
mkdir -p /tmp/cpu-venv-dir
cd /tmp/cpu-venv-dir
uv python install 3.13.18
uv venv --python 3.13.18 /tmp/cpu-venv
uv --no-config pip install --python /tmp/cpu-venv/bin/python \
  --index-url https://download.pytorch.org/whl/cpu torch==2.14.1+cpu
uv --no-config pip install --python /tmp/cpu-venv/bin/python torchmetrics==1.9.0 numpy==2.5.5 scipy==1.18.1
cp /inputs/wheel.whl "/tmp/cpu-venv/torchzimtohrli-${VERSION}-py3-none-any.whl"
uv --no-config pip install --python /tmp/cpu-venv/bin/python --no-index --no-deps "/tmp/cpu-venv/torchzimtohrli-${VERSION}-py3-none-any.whl"
export PYTHONDONTWRITEBYTECODE=1
uv --no-config pip check --python /tmp/cpu-venv/bin/python

CPU_DISPATCH=$(/tmp/cpu-venv/bin/python -I -c 'import torch; print(torch.backends.cpu.get_cpu_capability())')
echo "CPU_DISPATCH=$CPU_DISPATCH"

# 5. Torch CPU 2x fresh-process 210-trial ODAQ (parallel on 2 cores, each 1 thread!) + odaq compare --installed + mutation control
T_CPU_ODAQ_S=$(ts); S_CPU_ODAQ_S=$(date +%s.%N)
test -n "$REGPIN"
mkdir /tmp/budgets /tmp/obs
cp /tmp/{cpu.json,cuda.json,grants.json,registration.json,variability} /tmp/budgets/
cp /tmp/odaq-work/odaq/manifest.json /tmp/budgets/
chmod -R a-w /tmp/budgets
/tmp/work/verifyzimtohrli/target/release/budgets /tmp/budgets "$REGPIN"
git -C /tmp/work/torchzimtohrli archive "$OBSERVER_COMMIT" tools/verification | tar -x -C /tmp/obs
export ZIMT_WHEEL_SHA256="$WHEEL_SHA256" ZIMT_OBSERVE_CALLS=1 VIRTUAL_ENV=/tmp/cpu-venv
$VIRTUAL_ENV/bin/python -I -B /tmp/obs/tools/verification/verify_wheel.py --check-only
echo VERIFIED_WHEEL
echo "SOURCE_PINS $(git -C /tmp/work/torchzimtohrli rev-parse HEAD) $(git -C /tmp/work/verifyzimtohrli rev-parse HEAD)"
sha256sum /tmp/obs/tools/verification/{verify_wheel,odaq_split}.py /tmp/work/torchzimtohrli/benchmarks/odaq.py /tmp/work/verifyzimtohrli/src/bin/odaq.rs
# Two complete repeats. Each part is a fresh process with one thread. odaq_split.py joins them into the
# files that one process writes, and refuses a missing, repeated, foreign or altered part.
S_SCORE_S=$(date +%s.%N)
$VIRTUAL_ENV/bin/python -I -B /tmp/obs/tools/verification/odaq_split.py /tmp/work/torchzimtohrli/benchmarks/odaq.py \
  /tmp/odaq-work/odaq "$ODAQ_MANIFEST_PIN" /tmp/split --cpus "$CORES" --capability AVX512
echo "CPU_SCORING elapsed=$(python3 -c "import time; print(round(time.time()-${S_SCORE_S},2))")"
for i in 1 2; do
  for ext in '' .installed.json .calls.json .paths .peaks .resources; do mv /tmp/split/$i.json$ext /tmp/cpu_odaq_$i.json$ext; done
  mv /tmp/split/$i.json.process /tmp/cpu_odaq_$i.meta
done
rmdir /tmp/split
cat /tmp/cpu_odaq_?.meta
join google_first "$GOOGLE_FIRST" google_second "$GOOGLE_SECOND"
cp /tmp/google.json /stage/odaq.json; cp /tmp/google.repeat.json /stage/odaq_repeat.json
cmp -s /stage/odaq.json /stage/odaq_repeat.json
GOOGLE_ODAQ_SUMMARY=$(/tmp/work/verifyzimtohrli/target/release/odaq /odaq/manifest.json "$ODAQ_MANIFEST_PIN" /stage/odaq.json)
echo "GOOGLE_ODAQ_SUMMARY=$GOOGLE_ODAQ_SUMMARY"
/tmp/work/verifyzimtohrli/target/release/odaq variation /tmp/odaq-work/odaq/manifest.json "$ODAQ_MANIFEST_PIN" /stage/odaq.json /stage/odaq_repeat.json > /tmp/var.json
jq -e '(.different_channels==0) and (.pairs==210) and (.first.rms.min_positive_gap>1.48e-7)' /tmp/var.json
jq -c .first.rms /tmp/var.json
chmod a-w /stage/odaq.json
sha256sum /tmp/cpu_odaq_1.json.{paths,peaks}
jq -e -s '.[0].pid!=.[1].pid' /tmp/cpu_odaq_?.meta
jq -c '{forward_ns:.timings.forward_ns, gpu_peak:([.resources.batches[].cuda_peak_allocated_bytes]|max),rss_peak:([.resources.batches[].process_peak_after_bytes]|max)}' /tmp/cpu_odaq_?.json.resources
for ext in '' .installed.json .calls.json .paths .peaks; do cmp -s /tmp/cpu_odaq_1.json$ext /tmp/cpu_odaq_2.json$ext; done
cp /tmp/cpu_odaq_1.json.installed.json /tmp/cpu_odaq_1.installed.json
CPU_RECEIPT_SHA=$(sha256sum /tmp/cpu_odaq_1.installed.json | cut -d' ' -f1)

CPU_ODAQ_COMPARE=$(/tmp/work/verifyzimtohrli/target/release/odaq compare \
  /tmp/odaq-work/odaq/manifest.json "$ODAQ_MANIFEST_PIN" /stage/odaq.json /tmp/cpu_odaq_1.json \
  /tmp/cpu_private_locator.json \
  --installed /tmp/cpu_odaq_1.installed.json "$CPU_RECEIPT_SHA" "$WHEEL_SHA256" cpu /tmp/budgets "$REGPIN" cpu)
echo "CPU_ODAQ_COMPARE=$CPU_ODAQ_COMPARE"
printf '%s\n' "$CPU_ODAQ_COMPARE" | jq -e '.pairs==210 and .channels==420 and .rms_checked==true and (.ranks | .split_ties==0 and .new_ties==0 and .reversals==0 and .changed_midranks==0)'

# Deliberate mutation control (exact binary32 bump) + restore
python3 - <<'PY'
import json, pathlib, struct
p = pathlib.Path("/tmp/cpu_odaq_1.json")
data = json.loads(p.read_text())
val = data["rows"][0]["distances"][0]
bumped = struct.unpack(">f", struct.pack(">f", val + 2.0**-10))[0]
data["rows"][0]["distances"][0] = float(bumped)
pathlib.Path("/tmp/cpu_odaq_mutated.json").write_text(json.dumps(data))
PY
MUT_COMPARE=$(/tmp/work/verifyzimtohrli/target/release/odaq compare \
  /tmp/odaq-work/odaq/manifest.json "$ODAQ_MANIFEST_PIN" /stage/odaq.json /tmp/cpu_odaq_mutated.json \
  /tmp/cpu_mut_locator.json)
if /tmp/work/verifyzimtohrli/target/release/odaq compare /tmp/odaq-work/odaq/manifest.json "$ODAQ_MANIFEST_PIN" /stage/odaq.json /tmp/cpu_odaq_mutated.json /tmp/rejected.json /tmp/budgets "$REGPIN" cpu >/dev/null 2>/tmp/control-error; then exit 1; fi
grep -E '^ODAQ comparison failed: channels over budget: [1-9]' /tmp/control-error
CPU_ODAQ_COMPARE="$CPU_ODAQ_COMPARE" MUT_COMPARE="$MUT_COMPARE" python3 - <<'PY'
import json, os
orig = json.loads(os.environ["CPU_ODAQ_COMPARE"])
mut = json.loads(os.environ["MUT_COMPARE"])
assert mut["max_abs_channel"] > 5e-4, mut
assert mut["max_abs_channel"] > orig["max_abs_channel"]
print("CPU_ODAQ_MUTATION_CONTROL=PASS", "mut_max_abs_channel=", mut["max_abs_channel"])
PY
# Restore check: rerun with original receipt -> identical output
CPU_ODAQ_RESTORE=$(/tmp/work/verifyzimtohrli/target/release/odaq compare \
  /tmp/odaq-work/odaq/manifest.json "$ODAQ_MANIFEST_PIN" /stage/odaq.json /tmp/cpu_odaq_1.json \
  /tmp/cpu_restore_locator.json \
  --installed /tmp/cpu_odaq_1.installed.json "$CPU_RECEIPT_SHA" "$WHEEL_SHA256" cpu /tmp/budgets "$REGPIN" cpu)
test "$CPU_ODAQ_COMPARE" = "$CPU_ODAQ_RESTORE"
echo "CPU_ODAQ_RESTORE=PASS"
CPU_ODAQ_SECOND=$(/tmp/work/verifyzimtohrli/target/release/odaq compare \
  /tmp/odaq-work/odaq/manifest.json "$ODAQ_MANIFEST_PIN" /stage/odaq.json /tmp/cpu_odaq_2.json \
  /tmp/cpu_second_private_locator.json \
  --installed /tmp/cpu_odaq_2.json.installed.json "$CPU_RECEIPT_SHA" "$WHEEL_SHA256" cpu /tmp/budgets "$REGPIN" cpu)
test "$CPU_ODAQ_COMPARE" = "$CPU_ODAQ_SECOND"

for i in 1 2; do
  src=/tmp/cpu_odaq_$i.json
  test -s "$src" && test -s "$src.installed.json" && test -s "$src.calls.json" && test -s "$src.paths" && test -s "$src.peaks"
  mkdir /tmp/audit_$i
  sha256sum "$src" "$src.installed.json" "$src.calls.json" "$src.paths" "$src.peaks" "$src.resources" > /tmp/audit_$i/digests
  cp /tmp/cpu_odaq_$i.meta /tmp/audit_$i/process.json
  printf '%s\n' "$CPU_ODAQ_COMPARE" > /tmp/audit_$i/comparison.json
  jq -c '{forward_ns:.timings.forward_ns, gpu_peak:([.resources.batches[].cuda_peak_allocated_bytes]|max),rss_peak:([.resources.batches[].process_peak_after_bytes]|max)}' "$src.resources" > /tmp/audit_$i/resources.json
  /tmp/cpu-venv/bin/python -I -B -c 'import json,torch,platform;print(json.dumps(dict(count=torch.cuda.device_count(),torch=torch.__version__,python=platform.python_version())))' > /tmp/audit_$i/runtime.json

  test "$VIRTUAL_ENV" = "/tmp/cpu-venv"
  locator=/tmp/cpu_private_locator.json
  if [ "$i" = 2 ]; then locator=/tmp/cpu_second_private_locator.json; fi
  "$VIRTUAL_ENV/bin/python" -I -B - "$src" /stage/odaq.json "$locator" "$i" > /tmp/audit_$i/proof.json <<'PY'
import json, sys, hashlib, pathlib, os
src, ref, loc, i=sys.argv[1:]
def sha(b): return hashlib.sha256(b).hexdigest()
def bits(p):return pathlib.Path(p).read_bytes()
def read(p):return json.loads(bits(p))
pins='/tmp/work/verifyzimtohrli/adapters/reference/pins.json'
assert sha(bits(pins))=='7f12c0fd3b9bf14eaaae0ff978efc3b729d3a170fb9456ca1970e4314c42cc9e'
assert read(loc)['channel'] is not None and read(loc)['rms'] is not None
assert sys.prefix==os.environ['VIRTUAL_ENV']
doc=read(src)
def canonical(f):return sorted((row['id'],row['distances']) for row in read(f)['rows'])
a,b=canonical(ref),canonical(src)
assert len(a)==len(b)==210 and [r[0] for r in a]==[r[0] for r in b]
first=next((k,j,p,q) for (k,l),(_,m) in zip(a,b) for j,(p,q) in enumerate(zip(l,m)) if p!=q)
def sig(x):return sha(json.dumps(x,separators=(',',':'),allow_nan=False).encode())
key=lambda r: sum(t*t for t in r['distances'])
lo=min(doc['rows'],key=key)
hi=max(doc['rows'],key=key)
assert key(lo)<key(hi)
lo['distances'],hi['distances']=hi['distances'],lo['distances']
pathlib.Path('/tmp/swap'+i+'.json').write_text(json.dumps(doc))
print(json.dumps(dict(raw=sha(bits(ref)),semantic=sig(a),first=sig(first),locator=sha(bits(loc)),env=sys.prefix,google=read(pins)['downloads']['google'],pins=sha(bits(pins)),gap=read('/tmp/var.json')['first']['rms'],cpu=next((l.split(':',1)[1].strip() for l in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),None))))
PY
  /tmp/work/verifyzimtohrli/target/release/odaq compare /tmp/odaq-work/odaq/manifest.json "$ODAQ_MANIFEST_PIN" /stage/odaq.json /tmp/swap$i.json /tmp/swap_locator$i.json | jq -ce '.ranks|select(.reversals>0 and .changed_midranks>0)' > /tmp/audit_$i/swap.json
  tar czf /tmp/audit_$i.tgz -C /tmp/audit_$i digests process.json comparison.json resources.json runtime.json proof.json swap.json
  sha256sum /tmp/audit_$i.tgz
done


# 6. 129 synthetic controls (2x scalar + 1x 20 rotated batches) + controls recount + fault injection
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /tmp/cpu-venv/bin/python -I /tmp/work/torchzimtohrli/tools/replay_controls.py \
  /tmp/work/verifyzimtohrli/fixtures/synthetic/v1.json /tmp/inputs /tmp/cpu_ctrl_1.json --native /stage/fixtures.json
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /tmp/cpu-venv/bin/python -I /tmp/work/torchzimtohrli/tools/replay_controls.py \
  /tmp/work/verifyzimtohrli/fixtures/synthetic/v1.json /tmp/inputs /tmp/cpu_ctrl_2.json --native /stage/fixtures.json
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /tmp/cpu-venv/bin/python -I /tmp/work/torchzimtohrli/tools/replay_controls.py \
  /tmp/work/verifyzimtohrli/fixtures/synthetic/v1.json /tmp/inputs /tmp/cpu_ctrl_batched.json --native-batches /stage/fixtures.json
S_CPU_ODAQ_E=$(date +%s.%N); T_CPU_ODAQ_E=$(ts)

# 7. Recount controls, fault injection, resonator + Rust energy, signs-96 gradient probe
T_CPU_DIAG_S=$(ts); S_CPU_DIAG_S=$(date +%s.%N)
CHECK_BATCHES=$(python3 - <<'PY'
import json
from pathlib import Path
c1 = json.loads(Path("/tmp/cpu_ctrl_1.json").read_text())
cb = json.loads(Path("/tmp/cpu_ctrl_batched.json").read_text())
order = json.loads(Path("/tmp/cpu_ctrl_batched.json.batch-order.json").read_text())
assert c1["comparison"]["candidate_score_sha256"] == cb["comparison"]["candidate_score_sha256"] == order["candidate_score_sha256"]
assert len(order["calls"]) == 20
inv = json.loads(Path("/tmp/work/verifyzimtohrli/fixtures/synthetic/v1.json").read_text())
groups = {}
for idx, case in enumerate(inv):
    groups.setdefault(tuple(case["shape"]), []).append(idx)
expected_calls = [{"shape": [len(idxs), ch, smp], "indices": idxs[1:] + idxs[:1]} for (ch, smp), idxs in groups.items()]
assert order["calls"] == expected_calls, "rotated batch order mismatch!"
print(json.dumps(dict(rotated_batches_verified=len(order["calls"]),candidate_score_sha256=order["candidate_score_sha256"])))
PY
)
echo "CHECK_BATCHES=$CHECK_BATCHES"

# Independent recount of 129 synthetic controls (154 channels): scalar1 vs scalar2 vs batched vs Google SSE2 + 1-bit fault control
CTRL_RECOUNT=$(python3 - <<'PY'
import hashlib, json, struct
from pathlib import Path

def load_rows(path):
    return json.loads(Path(path).read_text())

def score_sha(rows):
    h = hashlib.sha256()
    for r in rows:
        w = struct.pack(">f", r["distance"])
        h.update(f"{r['id']}:{r['channel']}:{w.hex()}\n".encode())
    return h.hexdigest()

def f32_word(x):
    return struct.unpack(">I", struct.pack(">f", x))[0]

def ulp_diff(a, b):
    wa, wb = f32_word(a), f32_word(b)
    return abs(wa - wb)

native_doc = load_rows("/stage/fixtures.json")
g_rows = native_doc["profiles"]["google_latest"]["rows"]
c1 = load_rows("/tmp/cpu_ctrl_1.json")
c2 = load_rows("/tmp/cpu_ctrl_2.json")
cb = load_rows("/tmp/cpu_ctrl_batched.json")

assert len(g_rows) == 154 and len(c1["rows"]) == 154 and len(c2["rows"]) == 154 and len(cb["rows"]) == 154
assert c1["comparison"]["candidate_score_sha256"] == c2["comparison"]["candidate_score_sha256"]
assert c1["comparison"]["candidate_score_sha256"] == cb["comparison"]["candidate_score_sha256"]

# Verify exact word identity across c1, c2, cb
for r1, r2, rb in zip(c1["rows"], c2["rows"], cb["rows"], strict=True):
    assert (r1["id"], r1["channel"]) == (r2["id"], r2["channel"]) == (rb["id"], rb["channel"])
    assert f32_word(r1["distance"]) == f32_word(r2["distance"]) == f32_word(rb["distance"])

# Compare against Google SSE2
diffs = []
max_abs = 0.0
for gr, cr in zip(g_rows, c1["rows"], strict=True):
    assert (gr["id"], gr["channel"]) == (cr["id"], cr["channel"])
    gw, cw = f32_word(gr["distance"]), f32_word(cr["distance"])
    if gw != cw:
        ad = abs(gr["distance"] - cr["distance"])
        max_abs = max(max_abs, ad)
        diffs.append({
            "id": gr["id"], "channel": gr["channel"],
            "google_word": f"{gw:08x}", "candidate_word": f"{cw:08x}",
            "abs_diff": ad, "ulp": abs(gw - cw),
        })
assert max_abs <= 2**-24, f"max_abs exceeded 2^-24: {max_abs}"

# Deliberate 1-bit fault injection on first-1 ch 0 + restore
fault_rows = [dict(r) for r in c2["rows"]]
for r in fault_rows:
    if r["id"] == "first-1" and r["channel"] == 0:
        r["distance"] = struct.unpack(">f", struct.pack(">I", f32_word(r["distance"]) ^ 1))[0]
        break
fault_diffs = [(r1["id"], r1["channel"], ulp_diff(r1["distance"], r2["distance"]))
               for r1, r2 in zip(c1["rows"], fault_rows, strict=True)
               if f32_word(r1["distance"]) != f32_word(r2["distance"])]
assert len(fault_diffs) == 1 and fault_diffs[0] == ("first-1", 0, 1), fault_diffs

print(json.dumps({
    "channels": 154,
    "candidate_score_sha256": c1["comparison"]["candidate_score_sha256"],
    "scalar_repeat_diffs": 0,
    "batched_repeat_diffs": 0,
    "google_diff_count": len(diffs),
    "google_max_abs": max_abs,
    "first_google_diff": diffs[0] if diffs else None,
    "fault_injection_pass": True,
    "fault_diff": fault_diffs[0],
}))
PY
)
echo "CTRL_RECOUNT=$CTRL_RECOUNT"

# CPU resonator + controls check-energy + Rust energy recount
/tmp/cpu-venv/bin/python -I /tmp/work/torchzimtohrli/tools/probe_resonator.py /stage --energy-words /tmp/energy.json > /tmp/resonator-obs.txt
cat /tmp/resonator-obs.txt
CHECK_ENERGY=$(/tmp/work/verifyzimtohrli/target/release/controls check-energy /tmp/resonator-obs.txt)
RUST_ENERGY=$(/tmp/work/verifyzimtohrli/target/release/energy /stage /tmp/resonator-obs.txt /tmp/energy.json)
echo "CHECK_ENERGY=$CHECK_ENERGY"
echo "RUST_ENERGY=$RUST_ENERGY"

# signs-96 directional gradient probe on installed wheel (CPU)
CPU_GRAD=$(/tmp/cpu-venv/bin/python -I /tmp/work/torchzimtohrli/tools/probe_gradients.py --device cpu --case signs-96)
echo "CPU_GRAD=$CPU_GRAD"
S_CPU_DIAG_E=$(date +%s.%N); T_CPU_DIAG_E=$(ts)

# Emit clean public summary JSON (ZERO private ODAQ locators/per-trial rows)
export WHEEL_SHA256 CPU_DISPATCH NATIVE_REPEAT GOOGLE_ODAQ_SUMMARY CPU_ODAQ_COMPARE CHECK_BATCHES CTRL_RECOUNT CHECK_ENERGY RUST_ENERGY CPU_GRAD
export T_ODAQ_STAGE_S T_ODAQ_STAGE_E S_ODAQ_STAGE_S S_ODAQ_STAGE_E
export T_GOOGLE_BUILD_S T_GOOGLE_BUILD_E S_GOOGLE_BUILD_S S_GOOGLE_BUILD_E
export T_GOOGLE_RUN_S T_GOOGLE_RUN_E S_GOOGLE_RUN_S S_GOOGLE_RUN_E
export T_CPU_ODAQ_S T_CPU_ODAQ_E S_CPU_ODAQ_S S_CPU_ODAQ_E
export T_CPU_DIAG_S T_CPU_DIAG_E S_CPU_DIAG_S S_CPU_DIAG_E
python3 - <<'PY'
import json, os
e = os.environ
summary = {
    "wheel_sha256": e["WHEEL_SHA256"],
    "cpu_dispatch": e["CPU_DISPATCH"],
    "native_repeat_log": e["NATIVE_REPEAT"],
    "google_odaq": json.loads(e["GOOGLE_ODAQ_SUMMARY"]),
    "cpu_odaq_compare": json.loads(e["CPU_ODAQ_COMPARE"]),
    "cpu_odaq_1": json.loads(open("/tmp/cpu_odaq_1.meta").read()),
    "cpu_odaq_2": json.loads(open("/tmp/cpu_odaq_2.meta").read()),
    "check_batches": json.loads(e["CHECK_BATCHES"]),
    "ctrl_recount": json.loads(e["CTRL_RECOUNT"]),
    "check_energy": json.loads(e["CHECK_ENERGY"]),
    "rust_energy": json.loads(e["RUST_ENERGY"]),
    "resonator_obs": open("/tmp/resonator-obs.txt").read(),
    "cpu_grad": json.loads(e["CPU_GRAD"]),
    "timings": {
        "odaq_stage": {"start": e["T_ODAQ_STAGE_S"], "end": e["T_ODAQ_STAGE_E"], "elapsed_s": round(float(e["S_ODAQ_STAGE_E"]) - float(e["S_ODAQ_STAGE_S"]), 2)},
        "google_build": {"start": e["T_GOOGLE_BUILD_S"], "end": e["T_GOOGLE_BUILD_E"], "elapsed_s": round(float(e["S_GOOGLE_BUILD_E"]) - float(e["S_GOOGLE_BUILD_S"]), 2)},
        "google_run": {"start": e["T_GOOGLE_RUN_S"], "end": e["T_GOOGLE_RUN_E"], "elapsed_s": round(float(e["S_GOOGLE_RUN_E"]) - float(e["S_GOOGLE_RUN_S"]), 2)},
        "cpu_odaq_and_controls": {"start": e["T_CPU_ODAQ_S"], "end": e["T_CPU_ODAQ_E"], "elapsed_s": round(float(e["S_CPU_ODAQ_E"]) - float(e["S_CPU_ODAQ_S"]), 2)},
        "cpu_diag_resonator_grad": {"start": e["T_CPU_DIAG_S"], "end": e["T_CPU_DIAG_E"], "elapsed_s": round(float(e["S_CPU_DIAG_E"]) - float(e["S_CPU_DIAG_S"]), 2)},
    },
}
with open("/tmp/stage2a_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print("STAGE2A_SUMMARY_READY")
PY
echo "STAGE2A_END $(ts)"
'''


def main() -> int:
    wheel_path = Path(os.environ["WHEEL"])
    assert wheel_path.name == f"torchzimtohrli-{VERSION}-py3-none-any.whl", wheel_path
    wheel_sha = hashlib.sha256(wheel_path.read_bytes()).hexdigest()
    assert wheel_sha == os.environ["WHEEL_SHA256"], wheel_sha
    policy = {name: (HERE / "policy" / name).read_bytes() for name in ("registration.json", "variability", "cpu.json", "cuda.json", "grants.json")}
    assert hashlib.sha256(policy["registration.json"]).hexdigest() == REG_SHA256
    # Look before we rent, because we never overwrite an earlier run.
    earlier = [p for p in (HERE / "review/cpu", HERE / "stage2a_summary.json") if p.exists()]
    if earlier:
        print("Move the earlier run away first:", *earlier, flush=True)
        return 1
    result = 1  # modal hides Ctrl-C inside app.run().
    print(f"Using retained wheel {wheel_path} sha256={wheel_sha}", flush=True)

    t0 = time.perf_counter()
    start_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    image = (
        modal.Image.from_registry("ubuntu:24.04", add_python=None)
        .run_commands(
            "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "
            "ca-certificates curl git gcc-14 g++-14 libc6-dev pkg-config python3 xz-utils tar gzip jq util-linux",
            "ln -sf /usr/bin/gcc-14 /usr/local/bin/gcc && ln -sf /usr/bin/g++-14 /usr/local/bin/g++",
            # Install exact pinned Ubuntu 24.04 ffmpeg=7:6.1.1-3ubuntu5
            "cd /tmp && apt-get download ffmpeg=7:6.1.1-3ubuntu5 && mv ffmpeg_*.deb decoder.deb "
            "&& echo '1a23baace5f2688a47e28119aedae6993cd638e6279a7227dfc52d9a337a1c17  decoder.deb' | sha256sum -c - "
            "&& DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends ./decoder.deb "
            "&& rm -f decoder.deb "
            "&& echo 'ed16af623947494a72e284b6eb8ff225f2da22b38b5d5069c2fd4b4ba3384e41  /usr/bin/ffmpeg' | sha256sum -c -",
            # Install pinned uv 0.13.10
            "curl -fsSL https://github.com/astral-sh/uv/releases/download/0.13.10/uv-x86_64-unknown-linux-gnu.tar.gz -o /tmp/uv.tgz "
            "&& echo 'bf65ac1a0af10f92c522d91ac096c7c0a39657647b155577e7836c2cbbb4526c  /tmp/uv.tgz' | sha256sum -c - "
            "&& mkdir -p /root/.local/bin && tar -xzf /tmp/uv.tgz -C /tmp && mv /tmp/uv-x86_64-unknown-linux-gnu/uv /root/.local/bin/uv && rm -rf /tmp/uv*",
            # Install pinned Rust 1.100.1
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.100.1",
        )
        .add_local_file(wheel_path, remote_path="/inputs/wheel.whl")
    )

    app = modal.App("torchzimtohrli-stage2a-cpu-odaq")
    with modal.enable_output(), app.run():
        sandbox = modal.Sandbox.create(
            "sleep", "2700",
            app=app,
            image=image,
            cpu=(CORES, CORES),
            memory=(MEMORY_MIB, MEMORY_MIB),
            timeout=2700,
        )
        try:
            print(f"APP_ID={app.app_id} SANDBOX_ID={sandbox.object_id}", flush=True)
            for name, data in policy.items():
                sandbox.filesystem.write_bytes(data, "/tmp/" + name)
            env_prefix = (
                f"export TORCH_COMMIT={shlex.quote(TORCH_COMMIT)}; "
                f"export VERIFIER_COMMIT={shlex.quote(VERIFIER_COMMIT)}; "
                f"export VERSION={shlex.quote(VERSION)}; "
                f"export OBSERVER_COMMIT={OBSERVER_COMMIT} CORES={CORES}; "
                f"export WHEEL_SHA256={shlex.quote(wheel_sha)}; "
                f"export REGPIN={shlex.quote(REG_SHA256)}; "
                f"export ODAQ_COMMIT={shlex.quote(ODAQ_COMMIT)}; "
                f"export ODAQ_MANIFEST_PIN={shlex.quote(ODAQ_MANIFEST_PIN)}; "
                f"export COLLECTION_URL={shlex.quote(COLLECTION_URL)}; "
                f"export COLLECTION_SHA256={shlex.quote(COLLECTION_SHA256)}; "
            )
            proc = sandbox.exec("bash", "-c", env_prefix + "exec 2>&1; " + WORKER_SCRIPT)
            for line in proc.stdout:
                print(line, end="", flush=True)
            rc = proc.wait()
            stderr_text = proc.stderr.read()
            if stderr_text:
                print("=== STDERR ===", flush=True)
                print(stderr_text[-4000:], flush=True)
            if rc != 0:
                print(f"STAGE2A FAILED rc={rc}", flush=True)
                return rc
            for i in [1,2]:
                folder=HERE/"review"/"cpu"/str(i)
                folder.mkdir(mode=0o700,parents=True,exist_ok=False)
                (folder/"audit.tgz").write_bytes(sandbox.filesystem.read_bytes(f"/tmp/audit_{i}.tgz"))
            cat_proc = sandbox.exec("cat", "/tmp/stage2a_summary.json")
            data = cat_proc.stdout.read().encode("utf-8")
            assert cat_proc.wait() == 0
            (HERE / "stage2a_summary.json").write_bytes(data)
            result = 0
        finally:
            sandbox.terminate()
            print("TERMINATED",sandbox.object_id,round(time.perf_counter()-t0,2),flush=True)

    elapsed = round(time.perf_counter() - t0, 2)
    end_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"STAGE2A_WALL start={start_utc} end={end_utc} elapsed_s={elapsed} app={app.app_id}", flush=True)
    print(f"STAGE2A_RESULT {'PASS' if result == 0 else 'FAIL'}", flush=True)
    return result


if __name__ == "__main__":
    sys.exit(main())
