# /// script
# requires-python = ">=3.11"
# dependencies = ["modal==1.7.0"]
# ///
"""Stage 2b: A100-40GB CUDA full 210-trial ODAQ, 129 synthetic controls, signs-96, and installed-wheel CUDA pytest.

A copy of the 0.9.9 script for the release after it, with the same checks in another order. After the setup,
one chain stages the recordings and then runs Google twice side by side. Meanwhile the other chain runs the GPU
tests, the synthetic controls and the gradient probe. Our two timed passes start when both chains have passed."""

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
    sys.exit("This rents a Modal worker with an A100. Pass --run to start.")
import modal

TORCH_COMMIT = os.environ["TORCH_SHA"]
VERIFIER_COMMIT = os.environ["DATED_SHA"]
assert all(len(c) == 40 and not set(c) - set("0123456789abcdef") for c in (TORCH_COMMIT, VERIFIER_COMMIT))
REG_SHA256 = os.environ["REG_SHA256"]
assert os.environ["MODAL_PROFILE"]
VERSION = os.environ["VERSION"]
# The reviewed torchzimtohrli commit whose tools/verification we run, the same as in odaq_cpu.py.
OBSERVER_COMMIT = os.environ["OBSERVER_SHA"]
assert len(OBSERVER_COMMIT) == 40 and not set(OBSERVER_COMMIT) - set("0123456789abcdef")
IMAGE = "pytorch/pytorch@sha256:3c0b174a1339193a5bcc4b37d737c9f5ca3c4782a2293d3888e4271367eddf44"
ODAQ_COMMIT = "64f2f2e7f8bc43a788d534a6c95a1372eacccf3b"
ODAQ_MANIFEST_PIN = "42ad571d4e6d04da2bc067e900d860efbe989fd999d06a306703d695ffc5ab6d"
COLLECTION_URL = "https://raw.githubusercontent.com/turian/torchzimtohrli/5fbaf1bf30a3ecb42384e8ad6705c1fd4fd935ae/benchmarks/odaq_collection.py"
COLLECTION_SHA256 = "6fe39832b43b94cf38b684eff626a6ca160ee06c7a556dcda8b301aed2a690a6"
GOOGLE_URL = "https://codeload.github.com/google/zimtohrli/tar.gz/bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94"
GOOGLE_SHA256 = "1b0c4aa97f306eab1d8773e1e9aaa201a713e4436aa0dee70e0b9a9e7b8a5e91"
HIGHWAY_URL = "https://codeload.github.com/google/highway/tar.gz/7fff3c667fb62475cdfb2b6c441452c8223c1a67"
HIGHWAY_SHA256 = "609c611e6445bb7bf80a6c426a771ecb34b91fbc9cc207b21f81df31af93cc56"
PYOHRLI_CXXFLAGS = "-O3 -march=x86-64 -ffp-contract=off -DHWY_COMPILE_ONLY_STATIC"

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
echo "STAGE2B_START $(ts)"
trap 'echo "failed at worker line $LINENO"' ERR
T_TOTAL_S=$(ts); S_TOTAL_S=$(date +%s.%N)

export PATH="$HOME/.cargo/bin:$PATH"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PIP_BREAK_SYSTEM_PACKAGES=1

# Verify exact wheel digest and install outside any checkout
ACTUAL_WHEEL_SHA=$(sha256sum /inputs/wheel.whl | cut -d' ' -f1)
test "$ACTUAL_WHEEL_SHA" = "$WHEEL_SHA256"
python -m venv --without-pip --system-site-packages /tmp/cuda-venv
export PATH="/tmp/cuda-venv/bin:$PATH"
cp /inputs/wheel.whl "/tmp/cuda-venv/torchzimtohrli-${VERSION}-py3-none-any.whl"
python -m pip install --ignore-installed -q --no-deps --no-compile --no-index "/tmp/cuda-venv/torchzimtohrli-${VERSION}-py3-none-any.whl"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONDONTWRITEBYTECODE=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

# Probe CUDA environment & installed wheel location
CUDA_ENV=$(python -I -B - <<'PY'
import json, platform, sys
from pathlib import Path
import torch, torchzimtohrli
from torchzimtohrli import _cuda_fused
assert Path(torchzimtohrli.__file__).resolve().is_relative_to(Path('/tmp/cuda-venv'))
dev = torch.device("cuda", 0)
print(json.dumps({
    "python": platform.python_version(),
    "torch": torch.__version__,
    "cuda_build": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),
    "gpu": torch.cuda.get_device_name(0),
    "capability": list(torch.cuda.get_device_capability(0)),
    "fused_available": _cuda_fused.available(dev),
    "wheel_file": str(Path(torchzimtohrli.__file__).resolve()),
}))
PY
)
echo "CUDA_ENV=$CUDA_ENV"
test "$(nvidia-smi --query-gpu=name --format=csv,noheader)" = NVIDIA\ A100-SXM4-40GB || { echo 'OUT_OF_PROFILE_GPU'; exit 42; }
test "$(nvidia-smi --query-gpu=mig.mode.current --format=csv,noheader)" = Disabled

# Clone repos (kept strictly outside import path; tests run with python -I from /tmp/test-run)
mkdir -p /tmp/work
git clone --quiet https://github.com/turian/verifyzimtohrli.git /tmp/work/verifyzimtohrli
git -C /tmp/work/verifyzimtohrli checkout --quiet "$VERIFIER_COMMIT"
git clone --quiet https://github.com/turian/torchzimtohrli.git /tmp/work/torchzimtohrli
git -C /tmp/work/torchzimtohrli checkout --quiet "$TORCH_COMMIT"

# Build verifyzimtohrli odaq & synthetic binaries
cd /tmp/work/verifyzimtohrli
# Optimized tools decode and check the recordings faster, which repays the longer build.
# We keep the overflow checks and assertions of a debug build.
export CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS=true CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS=true
cargo build --release --locked --bin wav-guard --bin check_stage --bin budgets --bin odaq --bin synthetic

# Build pinned Google C++ Pyohrli static SSE2 into /opt/pyohrli
mkdir -p /tmp/pyohrli_build/src/third_party/highway
curl -fsSL --proto =https -o /tmp/pyohrli_build/zimt.tgz "$GOOGLE_URL"
echo "${GOOGLE_SHA256}  /tmp/pyohrli_build/zimt.tgz" | sha256sum -c -
curl -fsSL --proto =https -o /tmp/pyohrli_build/hwy.tgz "$HIGHWAY_URL"
echo "${HIGHWAY_SHA256}  /tmp/pyohrli_build/hwy.tgz" | sha256sum -c -
tar -xzf /tmp/pyohrli_build/zimt.tgz -C /tmp/pyohrli_build/src --strip-components=1
tar -xzf /tmp/pyohrli_build/hwy.tgz -C /tmp/pyohrli_build/src/third_party/highway --strip-components=1
(cd /tmp/pyohrli_build/src && CC=gcc CXX=g++ CXXFLAGS="$PYOHRLI_CXXFLAGS" python setup.py -q build --build-lib /opt/pyohrli)
rm -rf /tmp/pyohrli_build

mkdir /tmp/obs
git -C /tmp/work/torchzimtohrli archive "$OBSERVER_COMMIT" tools/verification | tar -x -C /tmp/obs
export ZIMT_WHEEL_SHA256="$WHEEL_SHA256" ZIMT_OBSERVE_CALLS=1 VIRTUAL_ENV=/tmp/cuda-venv
$VIRTUAL_ENV/bin/python -I -B /tmp/obs/tools/verification/verify_wheel.py --check-only
echo VERIFIED_WHEEL
echo "SOURCE_PINS $(git -C /tmp/work/torchzimtohrli rev-parse HEAD) $(git -C /tmp/work/verifyzimtohrli rev-parse HEAD)"
sha256sum /tmp/obs/tools/verification/verify_wheel.py /tmp/work/torchzimtohrli/benchmarks/odaq.py /tmp/work/verifyzimtohrli/src/bin/odaq.rs

# The recordings, then Google's two complete passes in two processes side by side. This chain needs only the CPU.
cat > /tmp/google_score.py <<'PY'
import hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/opt/pyohrli")
import pyohrli

stage = Path("/tmp/odaq-work/odaq")
raw = (stage / "manifest.json").read_bytes()
pin = hashlib.sha256(raw).hexdigest()
assert pin == "42ad571d4e6d04da2bc067e900d860efbe989fd999d06a306703d695ffc5ab6d"
manifest = json.loads(raw)
metric = pyohrli.Pyohrli()
cache = {}
def load_pcm(sha, channels, samples):
    if sha not in cache:
        b = (stage / f"{sha}.f32le").read_bytes()
        assert hashlib.sha256(b).hexdigest() == sha
        cache[sha] = np.frombuffer(b, dtype="<f4").reshape(channels, samples)
    return cache[sha]
rows = []
for pair in manifest["pairs"]:
    ref = load_pcm(pair["reference_sha256"], pair["channels"], pair["samples_per_channel"])
    est = load_pcm(pair["estimate_sha256"], pair["channels"], pair["samples_per_channel"])
    d0 = float(metric.distance(np.ascontiguousarray(ref[0]), np.ascontiguousarray(est[0])))
    d1 = float(metric.distance(np.ascontiguousarray(ref[1]), np.ascontiguousarray(est[1])))
    rows.append({"id": pair["id"], "distances": [d0, d1]})
Path(sys.argv[1]).write_text(json.dumps({
    "version": manifest["version"],
    "manifest_sha256": pin,
    "profile": "google",
    "rows": rows,
}, allow_nan=False))
PY

recordings_and_google() {
# Stage ODAQ from turian/ODAQ-Collection@64f2f2e7 and verify exact manifest SHA-256
mkdir -p /tmp/odaq-work
cd /tmp/odaq-work
export ZIMT_WAV_GUARD=/tmp/work/verifyzimtohrli/target/release/wav-guard ZIMT_CHECK_STAGE=/tmp/work/verifyzimtohrli/target/release/check_stage
test -x "$ZIMT_WAV_GUARD" && test -x "$ZIMT_CHECK_STAGE"
trap 'echo "staging failed"; if [ -e stage.stderr ]; then grep -oE "(WAV ingestion guard rejected ODAQ input|strict WAV decode rejected ODAQ audio|ODAQ (manifest SHA-256|decoder receipt|decoder SHA-256) mismatch|ODAQ stage PCM check failed|[A-Za-z]+Error:)" stage.stderr | tail -4; fi' ERR
curl --proto '=https' --proto-redir '=https' -fsSL -o collection.py "$COLLECTION_URL"
echo "${COLLECTION_SHA256}  collection.py" | sha256sum -c -
python -I /tmp/work/verifyzimtohrli/adapters/odaq/stage.py --decoder-pin > decoder.sha256 2>stage.stderr
python -I collection.py --decoder-sha256 "$(cat decoder.sha256)" -- \
  "$ODAQ_COMMIT" /tmp/work/verifyzimtohrli/adapters/odaq/stage.py odaq 2>>stage.stderr
python -I /tmp/work/verifyzimtohrli/adapters/odaq/stage.py --verify-receipt odaq \
  --decoder-sha256 "$(cat decoder.sha256)" --manifest-sha256 "$ODAQ_MANIFEST_PIN" 2>>stage.stderr
echo "A100_ODAQ_STAGED manifest=${ODAQ_MANIFEST_PIN}"
echo "GOOGLE_START $(ts)"
local first second
python -I /tmp/google_score.py /tmp/google_odaq.json & first=$!
python -I /tmp/google_score.py /tmp/google_odaq_repeat.json & second=$!
wait "$first"
wait "$second"
test -s /tmp/google_odaq.json && test -s /tmp/google_odaq_repeat.json
}

# Everything on the GPU that we do not time. It needs no recording. One process at a time uses the GPU.
gpu_checks() {
# 4. Installed-wheel CUDA pytest suite outside checkout (the CUDA test modules)
T_PYTEST_S=$(date +%s.%N)
mkdir -p /tmp/test-run
cp -r /tmp/work/torchzimtohrli/{tests,tools,benchmarks} /tmp/test-run/
cd /tmp/test-run
# Verify torchzimtohrli imports from site-packages, NOT checkout
python -I -B -c 'import torchzimtohrli; assert "/tmp/work/" not in torchzimtohrli.__file__ and "/tmp/test-run/" not in torchzimtohrli.__file__, torchzimtohrli.__file__'
PYTHONPATH=/tmp/test-run python -m pytest -q -rs -p no:cacheprovider \
  tests/test_cuda.py \
  tests/test_cuda_fused.py \
  tests/test_cuda_alignment.py \
  tests/test_cuda_walk.py \
  tests/test_cuda_walk_chunking.py \
  tests/test_cuda_exec_contracts.py \
  tests/test_cuda_invariants.py \
  tests/test_cuda_loader.py \
  tests/test_cuda_streams.py tests/test_cuda_gradient.py tests/test_cuda_trailing_sum.py | tee /tmp/cuda_pytest.out
T_PYTEST_E=$(date +%s.%N)
printf %s "$T_PYTEST_S $T_PYTEST_E" > /tmp/pytest.times

# 2. 129 synthetic controls (154 channels) on CUDA (2x fresh processes) + vs CPU & Google SSE2
/tmp/work/verifyzimtohrli/target/release/synthetic export /tmp/synth-inputs

cat > /tmp/run_synth_cuda.py <<'PY'
import hashlib, json, struct, sys
from pathlib import Path
import numpy as np
import torch
import torchzimtohrli

device = sys.argv[1]
out_path = Path(sys.argv[2])
if device == "cuda":
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

inv = json.loads(Path("/tmp/work/verifyzimtohrli/fixtures/synthetic/v1.json").read_text())
inputs_dir = Path("/tmp/synth-inputs")
rows = []
h = hashlib.sha256()
with torch.no_grad():
    for case in inv:
        fx = json.loads((inputs_dir / f"{case['id']}.json").read_text())
        ch, smp = case["shape"]
        ref_b = struct.pack(f"<{ch*smp}I", *(int(w, 16) for w in fx["reference"]["words"]))
        est_b = struct.pack(f"<{ch*smp}I", *(int(w, 16) for w in fx["estimate"]["words"]))
        ref = torch.frombuffer(bytearray(ref_b), dtype=torch.float32).reshape(ch, smp).to(device)
        est = torch.frombuffer(bytearray(est_b), dtype=torch.float32).reshape(ch, smp).to(device)
        dists = torchzimtohrli.zimtohrli(est, ref).cpu().tolist()
        for c, d in enumerate(dists):
            w = struct.pack(">f", float(d)).hex()
            h.update(f"{case['id']}\t{c}\t{w}\n".encode())
            rows.append({"id": case["id"], "channel": c, "word": w, "distance": float(d)})
out_path.write_text(json.dumps({"device": device, "rows": rows}))
PY

python -I -B /tmp/run_synth_cuda.py cuda /tmp/synth_cuda_1.json
python -I -B /tmp/run_synth_cuda.py cuda /tmp/synth_cuda_2.json
python -I -B /tmp/run_synth_cuda.py cpu /tmp/synth_cpu_local.json

CUDA_CTRL_SUMMARY=$(python -I -B - <<'PY'
import hashlib, json, struct, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/opt/pyohrli")
import pyohrli

c1 = json.loads(Path("/tmp/synth_cuda_1.json").read_text())["rows"]
c2 = json.loads(Path("/tmp/synth_cuda_2.json").read_text())["rows"]
cpu = json.loads(Path("/tmp/synth_cpu_local.json").read_text())["rows"]
assert len(c1) == 154 and c1 == c2, "CUDA repeat mismatch!"
cpu_diffs = [r for r, rc in zip(c1, cpu, strict=True) if r["word"] != rc["word"]]

inv = json.loads(Path("/tmp/work/verifyzimtohrli/fixtures/synthetic/v1.json").read_text())
inputs_dir = Path("/tmp/synth-inputs")
metric = pyohrli.Pyohrli()
g_rows = []
for case in inv:
    fx = json.loads((inputs_dir / f"{case['id']}.json").read_text())
    ch, smp = case["shape"]
    ref_b = struct.pack(f"<{ch*smp}I", *(int(w, 16) for w in fx["reference"]["words"]))
    est_b = struct.pack(f"<{ch*smp}I", *(int(w, 16) for w in fx["estimate"]["words"]))
    ref = np.frombuffer(ref_b, dtype="<f4").reshape(ch, smp)
    est = np.frombuffer(est_b, dtype="<f4").reshape(ch, smp)
    for c in range(ch):
        d = float(metric.distance(np.ascontiguousarray(ref[c]), np.ascontiguousarray(est[c])))
        g_rows.append({"id": case["id"], "channel": c, "samples": smp, "word": struct.pack(">f", d).hex(), "distance": d})

g_diffs = []
max_abs_g = 0.0
for gr, cr in zip(g_rows, c1, strict=True):
    if gr["word"] != cr["word"]:
        ad = abs(gr["distance"] - cr["distance"])
        max_abs_g = max(max_abs_g, ad)
        g_diffs.append({"id": gr["id"], "channel": gr["channel"], "google_word": gr["word"], "cuda_word": cr["word"], "abs_diff": ad})
assert max_abs_g <= 2**-24, f"CUDA vs Google max_abs={max_abs_g}"

# Match exact score_digest from replay_controls.py
sys.path.insert(0, "/tmp/work/torchzimtohrli/tools")
import replay_controls as rc
# Build rows matching replay_controls.score_digest input (id, channel, samples, reference_sha256, estimate_sha256, distance)
pairs = rc.preflight(Path("/tmp/work/verifyzimtohrli/fixtures/synthetic/v1.json"), inputs_dir)
meta_rows = [ch for p in pairs for ch in p.channels]
def exact_v1(rows):
    return rc.score_digest([{**m, "distance": r["distance"]} for m, r in zip(meta_rows, rows, strict=True)])

print(json.dumps({
    "channels": 154,
    "cuda_repeat_identical": True,
    "cuda_vs_cpu_diff_channels": len(cpu_diffs),
    "cuda_vs_cpu_max_abs": max((abs(a["distance"] - b["distance"]) for a, b in zip(c1, cpu)), default=0.0),
    "cuda_vs_google_diff_channels": len(g_diffs),
    "cuda_vs_google_max_abs": max_abs_g,
    "first_google_diff": g_diffs[0] if g_diffs else None,
    "google_score_sha256": exact_v1(g_rows),
    "cuda_score_sha256": exact_v1(c1),
    "cpu_score_sha256": exact_v1(cpu),
}))
PY
)
echo "CUDA_CTRL_SUMMARY=$CUDA_CTRL_SUMMARY"
printf %s "$CUDA_CTRL_SUMMARY" > /tmp/ctrl.summary

# 3. signs-96 directional gradient probe on installed wheel (CUDA)
CUDA_GRAD=$(python -I -B /tmp/work/torchzimtohrli/tools/probe_gradients.py --device cuda --case signs-96)
echo "CUDA_GRAD=$CUDA_GRAD"
printf %s "$CUDA_GRAD" > /tmp/grad.summary
# The scoring refuses an installed package with any extra file, such as __pycache__. -I ignores PYTHONDONTWRITEBYTECODE, hence -B above.
$VIRTUAL_ENV/bin/python -I -B /tmp/obs/tools/verification/verify_wheel.py --check-only || { echo 'the GPU checks changed the installed package'; return 1; }
}

chain recordings_and_google recordings_and_google > /tmp/chain.recordings_and_google.log 2>&1 & RECORDINGS=$!
chain gpu_checks gpu_checks > /tmp/chain.gpu_checks.log 2>&1 & CHECKS=$!
join recordings_and_google "$RECORDINGS" gpu_checks "$CHECKS"
# Our two timed passes below run alone.
test -z "$(jobs -r)"
CUDA_CTRL_SUMMARY=$(cat /tmp/ctrl.summary); CUDA_GRAD=$(cat /tmp/grad.summary)
PYTEST_LINE=$(tail -n 1 /tmp/cuda_pytest.out); read -r T_PYTEST_S T_PYTEST_E < <(cat /tmp/pytest.times; echo)
echo "$PYTEST_LINE" | grep -E '^[0-9]+ passed'
GOOGLE_ODAQ=$(/tmp/work/verifyzimtohrli/target/release/odaq /tmp/odaq-work/odaq/manifest.json "$ODAQ_MANIFEST_PIN" /tmp/google_odaq.json)
echo "A100_GOOGLE_ODAQ=$GOOGLE_ODAQ"

# 1. Torch CUDA 2x fresh-process 210-trial ODAQ via odaq_device.guard + odaq compare --installed + mutation control
cmp -s /tmp/google_odaq.json /tmp/google_odaq_repeat.json
/tmp/work/verifyzimtohrli/target/release/odaq variation /tmp/odaq-work/odaq/manifest.json "$ODAQ_MANIFEST_PIN" /tmp/google_odaq.json /tmp/google_odaq_repeat.json > /tmp/var.json
jq -e '(.different_channels==0) and (.pairs==210) and (.first.rms.min_positive_gap>1.48e-7)' /tmp/var.json
jq -c .first.rms /tmp/var.json
chmod a-w /tmp/google_odaq.json
test -n "$REGPIN"
mkdir /tmp/budgets
cp /tmp/{cpu.json,cuda.json,grants.json,registration.json,variability} /tmp/budgets/
cp /tmp/odaq-work/odaq/manifest.json /tmp/budgets/
chmod -R a-w /tmp/budgets
/tmp/work/verifyzimtohrli/target/release/budgets /tmp/budgets "$REGPIN"
export ZIMT_ODAQ_DEVICE=cuda TORCHZIMTOHRLI_STRICT_CUDA_FUSED=1
cat >/tmp/score.py <<'PY'
import os, json, runpy, sys, time, hashlib, resource
from pathlib import Path
import torch
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
device=os.environ['ZIMT_ODAQ_DEVICE']
if device=='cpu':
    assert torch.backends.cpu.get_cpu_capability() == 'AVX512'
    assert torch.get_num_threads()==1
else:
    assert torch.cuda.device_count()==1 and 'A100-SXM4-40GB' in torch.cuda.get_device_name(0)
    assert torch.version.cuda=='13.0' and torch.cuda.get_device_properties(0).total_memory>39*1024**3
    assert not torch.cuda.get_device_name(0).lower().count('mig')
assert not torch.is_deterministic_algorithms_warn_only_enabled() and torch.are_deterministic_algorithms_enabled() and not torch.backends.cudnn.benchmark
assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
out=Path(sys.argv[1])
launcher='/tmp/obs/tools/verification/verify_wheel.py'
sys.argv=[launcher,'/tmp/work/torchzimtohrli/benchmarks/odaq.py','/tmp/odaq-work/odaq',os.environ['ODAQ_MANIFEST_PIN'],str(out),'--device',device,'--resource-report',str(out)+'.resources']
t0=time.perf_counter()
from unittest.mock import patch
from torchzimtohrli import _api, _perceptual
observed_paths, observed_scales = [], []
scale_pair, nsim = _api.scale_pair, _api.nsim
def observe_scaling(reference,estimate):
    result=scale_pair(reference,estimate)
    fp=_perceptual.scale_fingerprint(reference,estimate)
    for i,b,g in zip(fp.indices.tolist(),fp.branch.tolist(),(fp.maxima>0).tolist(),strict=True):
        observed_scales.append([list(reference.shape[1:]),list(estimate.shape[1:]),i,b,g])
    return result
def observe_nsim(reference,estimate,paths,lengths,**options):
    for path,n in zip(paths.cpu(),lengths.tolist(),strict=True):
        observed_paths.append(hashlib.sha256(path[:n].to(torch.int64).contiguous().numpy().tobytes()).hexdigest())
    return nsim(reference,estimate,paths,lengths,**options)
with patch.object(_api,'scale_pair',observe_scaling),patch.object(_api,'nsim',observe_nsim):
    runpy.run_path(launcher,run_name='__main__')
assert len(observed_scales)==len(observed_paths)==420 and sum(len(r[2]) for r in observed_scales)==840
for suffix,content in (('.paths',observed_paths),('.peaks',observed_scales)):
    with Path(str(out)+suffix).open('x') as stream: json.dump(content,stream)

if device=='cuda': torch.cuda.synchronize()
print(json.dumps(dict(pid=os.getpid(),elapsed_s=round(time.perf_counter()-t0,3),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_gpu_bytes=torch.cuda.max_memory_allocated() if device=='cuda' else None,receipt_sha256=hashlib.sha256(Path(str(out)+'.installed.json').read_bytes()).hexdigest())))

PY
for i in 1 2; do
  echo "BEGIN cuda $i $(date -u)"
  $VIRTUAL_ENV/bin/python -I -B /tmp/score.py /tmp/cuda_odaq_$i.json > /tmp/cuda_odaq_$i.meta
  cat /tmp/cuda_odaq_$i.meta
done
unset ZIMT_ODAQ_DEVICE TORCHZIMTOHRLI_STRICT_CUDA_FUSED
sha256sum /tmp/cuda_odaq_1.json.{paths,peaks}
jq -e -s '.[0].pid!=.[1].pid' /tmp/cuda_odaq_?.meta
jq -c '{forward_ns:.timings.forward_ns, gpu_peak:([.resources.batches[].cuda_peak_allocated_bytes]|max),rss_peak:([.resources.batches[].process_peak_after_bytes]|max)}' /tmp/cuda_odaq_?.json.resources
for ext in '' .installed.json .calls.json .paths .peaks; do cmp -s /tmp/cuda_odaq_1.json$ext /tmp/cuda_odaq_2.json$ext; done
cp /tmp/cuda_odaq_1.json.installed.json /tmp/cuda_odaq_1.installed.json
CUDA_ODAQ_1=$(cat /tmp/cuda_odaq_1.meta)
CUDA_ODAQ_2=$(cat /tmp/cuda_odaq_2.meta)
CUDA_RECEIPT_SHA=$(sha256sum /tmp/cuda_odaq_1.installed.json | cut -d' ' -f1)
CUDA_ODAQ_COMPARE=$(/tmp/work/verifyzimtohrli/target/release/odaq compare \
  /tmp/odaq-work/odaq/manifest.json "$ODAQ_MANIFEST_PIN" /tmp/google_odaq.json /tmp/cuda_odaq_1.json \
  /tmp/cuda_private_locator.json \
  --installed /tmp/cuda_odaq_1.installed.json "$CUDA_RECEIPT_SHA" "$WHEEL_SHA256" cuda /tmp/budgets "$REGPIN" cuda)
echo "CUDA_ODAQ_COMPARE=$CUDA_ODAQ_COMPARE"
printf '%s\n' "$CUDA_ODAQ_COMPARE" | jq -e '.pairs==210 and .channels==420 and .rms_checked==true and (.ranks | .split_ties==0 and .new_ties==0 and .reversals==0 and .changed_midranks==0)'

# Deliberate mutation control + restore
python - <<'PY'
import json, pathlib, struct
data = json.loads(pathlib.Path("/tmp/cuda_odaq_1.json").read_text())
data["rows"][0]["distances"][0] = struct.unpack(">f",struct.pack(">f", data["rows"][0]["distances"][0] + 2**-10))[0]
pathlib.Path("/tmp/cuda_odaq_mut.json").write_text(json.dumps(data))
PY
CUDA_MUT=$(/tmp/work/verifyzimtohrli/target/release/odaq compare \
  /tmp/odaq-work/odaq/manifest.json "$ODAQ_MANIFEST_PIN" /tmp/google_odaq.json /tmp/cuda_odaq_mut.json \
  /tmp/cuda_mut_locator.json)
if /tmp/work/verifyzimtohrli/target/release/odaq compare /tmp/odaq-work/odaq/manifest.json "$ODAQ_MANIFEST_PIN" /tmp/google_odaq.json /tmp/cuda_odaq_mut.json /tmp/rejected.json /tmp/budgets "$REGPIN" cuda >/dev/null 2>/tmp/control-error; then exit 1; fi
grep -E '^ODAQ comparison failed: channels over budget: [1-9]' /tmp/control-error
CUDA_ODAQ_COMPARE="$CUDA_ODAQ_COMPARE" CUDA_MUT="$CUDA_MUT" python - <<'PY'
import json, os
orig = json.loads(os.environ["CUDA_ODAQ_COMPARE"])
mut = json.loads(os.environ["CUDA_MUT"])
assert mut["max_abs_channel"] > 5e-4 and mut["max_abs_channel"] > orig["max_abs_channel"]
print("CUDA_ODAQ_MUTATION_CONTROL=PASS")
PY
CUDA_RESTORE=$(/tmp/work/verifyzimtohrli/target/release/odaq compare \
  /tmp/odaq-work/odaq/manifest.json "$ODAQ_MANIFEST_PIN" /tmp/google_odaq.json /tmp/cuda_odaq_1.json \
  /tmp/cuda_restore_locator.json \
  --installed /tmp/cuda_odaq_1.installed.json "$CUDA_RECEIPT_SHA" "$WHEEL_SHA256" cuda /tmp/budgets "$REGPIN" cuda)
test "$CUDA_ODAQ_COMPARE" = "$CUDA_RESTORE"
echo "CUDA_ODAQ_RESTORE=PASS"
CUDA_ODAQ_SECOND=$(/tmp/work/verifyzimtohrli/target/release/odaq compare \
  /tmp/odaq-work/odaq/manifest.json "$ODAQ_MANIFEST_PIN" /tmp/google_odaq.json /tmp/cuda_odaq_2.json \
  /tmp/cuda_second_private_locator.json \
  --installed /tmp/cuda_odaq_2.json.installed.json "$CUDA_RECEIPT_SHA" "$WHEEL_SHA256" cuda /tmp/budgets "$REGPIN" cuda)
test "$CUDA_ODAQ_COMPARE" = "$CUDA_ODAQ_SECOND"

for i in 1 2; do
  src=/tmp/cuda_odaq_$i.json
  test -s "$src" && test -s "$src.installed.json" && test -s "$src.calls.json" && test -s "$src.paths" && test -s "$src.peaks"
  mkdir /tmp/audit_$i
  sha256sum "$src" "$src.installed.json" "$src.calls.json" "$src.paths" "$src.peaks" "$src.resources" > /tmp/audit_$i/digests
  cp /tmp/cuda_odaq_$i.meta /tmp/audit_$i/process.json
  printf '%s\n' "$CUDA_ODAQ_COMPARE" > /tmp/audit_$i/comparison.json
  jq -c '{forward_ns:.timings.forward_ns, gpu_peak:([.resources.batches[].cuda_peak_allocated_bytes]|max),rss_peak:([.resources.batches[].process_peak_after_bytes]|max)}' "$src.resources" > /tmp/audit_$i/resources.json
  /tmp/cuda-venv/bin/python -I -B -c 'import json,torch,platform;print(json.dumps(dict(count=torch.cuda.device_count(),torch=torch.__version__,python=platform.python_version())))' > /tmp/audit_$i/runtime.json

  test "$VIRTUAL_ENV" = "/tmp/cuda-venv"
  locator=/tmp/cuda_private_locator.json
  if [ "$i" = 2 ]; then locator=/tmp/cuda_second_private_locator.json; fi
  "$VIRTUAL_ENV/bin/python" -I -B - "$src" /tmp/google_odaq.json "$locator" "$i" > /tmp/audit_$i/proof.json <<'PY'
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
  /tmp/work/verifyzimtohrli/target/release/odaq compare /tmp/odaq-work/odaq/manifest.json "$ODAQ_MANIFEST_PIN" /tmp/google_odaq.json /tmp/swap$i.json /tmp/swap_locator$i.json | jq -ce '.ranks|select(.reversals>0 and .changed_midranks>0)' > /tmp/audit_$i/swap.json
  tar czf /tmp/audit_$i.tgz -C /tmp/audit_$i digests process.json comparison.json resources.json runtime.json proof.json swap.json
  sha256sum /tmp/audit_$i.tgz
done


S_TOTAL_E=$(date +%s.%N); T_TOTAL_E=$(ts)

export WHEEL_SHA256 CUDA_ENV GOOGLE_ODAQ CUDA_ODAQ_1 CUDA_ODAQ_2 CUDA_ODAQ_COMPARE CUDA_CTRL_SUMMARY CUDA_GRAD PYTEST_LINE T_PYTEST_S T_PYTEST_E T_TOTAL_S T_TOTAL_E S_TOTAL_S S_TOTAL_E
python - <<'PY'
import json, os
e = os.environ
summary = {
    "wheel_sha256": e["WHEEL_SHA256"],
    "cuda_env": json.loads(e["CUDA_ENV"]),
    "google_odaq": json.loads(e["GOOGLE_ODAQ"]),
    "cuda_odaq_1": json.loads(e["CUDA_ODAQ_1"]),
    "cuda_odaq_2": json.loads(e["CUDA_ODAQ_2"]),
    "cuda_odaq_compare": json.loads(e["CUDA_ODAQ_COMPARE"]),
    "cuda_ctrl": json.loads(e["CUDA_CTRL_SUMMARY"]),
    "cuda_grad": json.loads(e["CUDA_GRAD"]),
    "pytest_summary": e["PYTEST_LINE"],
    "pytest_elapsed_s": round(float(e["T_PYTEST_E"]) - float(e["T_PYTEST_S"]), 2),
    "timings": {
        "total": {"start": e["T_TOTAL_S"], "end": e["T_TOTAL_E"], "elapsed_s": round(float(e["S_TOTAL_E"]) - float(e["S_TOTAL_S"]), 2)},
    },
}
with open("/tmp/stage2b_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print("STAGE2B_SUMMARY_READY")
PY
echo "STAGE2B_END $(ts)"
'''


def main() -> int:
    wheel_path = Path(os.environ["WHEEL"])
    assert wheel_path.name == f"torchzimtohrli-{VERSION}-py3-none-any.whl", wheel_path
    wheel_sha = hashlib.sha256(wheel_path.read_bytes()).hexdigest()
    assert wheel_sha == os.environ["WHEEL_SHA256"], wheel_sha
    policy = {name: (HERE / "policy" / name).read_bytes() for name in ("registration.json", "variability", "cpu.json", "cuda.json", "grants.json")}
    assert hashlib.sha256(policy["registration.json"]).hexdigest() == REG_SHA256
    # Look before we rent, because we never overwrite an earlier run.
    earlier = [p for p in (HERE / "review/cuda", HERE / "stage2b_summary.json") if p.exists()]
    if earlier:
        print("Move the earlier run away first:", *earlier, flush=True)
        return 1
    result = 1  # modal hides Ctrl-C inside app.run().
    print(f"Using retained wheel {wheel_path} sha256={wheel_sha}", flush=True)

    t0 = time.perf_counter()
    start_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    image = (
        modal.Image.from_registry(IMAGE)
        .env({"PIP_BREAK_SYSTEM_PACKAGES": "1"})
        .run_commands(
            "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "
            "ca-certificates curl git gcc g++ libc6-dev pkg-config ffmpeg jq util-linux",
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.100.1",
        )
        .pip_install(
            "torchmetrics==1.9.0",
            "pytest==9.2.0",
            "packaging==26.4",
            "numpy==2.5.5",
            "scipy==1.18.1",
            "setuptools==84.2.1",
        )
        .add_local_file(wheel_path, remote_path="/inputs/wheel.whl")
    )

    app = modal.App("torchzimtohrli-stage2b-a100-odaq")
    with modal.enable_output(), app.run():
        sandbox = modal.Sandbox.create(
            "sleep", "2100",
            app=app,
            image=image,
            gpu="A100-40GB",
            cpu=(4, 4),
            memory=(16384, 16384),
            timeout=2100,
        )
        try:
            print(f"APP_ID={app.app_id} SANDBOX_ID={sandbox.object_id}", flush=True)
            for name, data in policy.items():
                sandbox.filesystem.write_bytes(data, "/tmp/" + name)
            env_prefix = (
                f"export TORCH_COMMIT={shlex.quote(TORCH_COMMIT)}; "
                f"export VERIFIER_COMMIT={shlex.quote(VERIFIER_COMMIT)}; "
                f"export VERSION={shlex.quote(VERSION)}; "
                f"export OBSERVER_COMMIT={OBSERVER_COMMIT}; "
                f"export WHEEL_SHA256={shlex.quote(wheel_sha)}; "
                f"export REGPIN={shlex.quote(REG_SHA256)}; "
                f"export ODAQ_COMMIT={shlex.quote(ODAQ_COMMIT)}; "
                f"export ODAQ_MANIFEST_PIN={shlex.quote(ODAQ_MANIFEST_PIN)}; "
                f"export COLLECTION_URL={shlex.quote(COLLECTION_URL)}; "
                f"export COLLECTION_SHA256={shlex.quote(COLLECTION_SHA256)}; "
                f"export GOOGLE_URL={shlex.quote(GOOGLE_URL)}; "
                f"export GOOGLE_SHA256={shlex.quote(GOOGLE_SHA256)}; "
                f"export HIGHWAY_URL={shlex.quote(HIGHWAY_URL)}; "
                f"export HIGHWAY_SHA256={shlex.quote(HIGHWAY_SHA256)}; "
                f"export PYOHRLI_CXXFLAGS={shlex.quote(PYOHRLI_CXXFLAGS)}; "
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
                print(f"STAGE2B FAILED rc={rc}", flush=True)
                return rc
            for i in [1,2]:
                folder=HERE/"review"/"cuda"/str(i)
                folder.mkdir(mode=0o700,parents=True,exist_ok=False)
                (folder/"audit.tgz").write_bytes(sandbox.filesystem.read_bytes(f"/tmp/audit_{i}.tgz"))
            cat_proc = sandbox.exec("cat", "/tmp/stage2b_summary.json")
            data = cat_proc.stdout.read().encode("utf-8")
            assert cat_proc.wait() == 0
            (HERE / "stage2b_summary.json").write_bytes(data)
            result = 0
        finally:
            sandbox.terminate()
            print("TERMINATED",sandbox.object_id,round(time.perf_counter()-t0,2),flush=True)

    elapsed = round(time.perf_counter() - t0, 2)
    end_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"STAGE2B_WALL start={start_utc} end={end_utc} elapsed_s={elapsed} app={app.app_id}", flush=True)
    print(f"STAGE2B_RESULT {'PASS' if result == 0 else 'FAIL'}", flush=True)
    return result


if __name__ == "__main__":
    sys.exit(main())
