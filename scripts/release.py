"""Read the hosted package receipt of each Python version for a release main commit."""

import argparse
import hashlib
import io
import json
import math
import re
import struct
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import check_dist as dist

REPO = "turian/torchzimtohrli"
PYTHONS = {
    "CPU compatibility": "3.13.18",
    "CPU on Python 3.12.16": "3.12.16",
    "CPU on Python 3.14.10": "3.14.10",
    "CPU on Python 3.15.2": "3.15.2",
}
# The job that builds and installs the archives, for each job above that tests the source.
# Before the split one job did both under the names above.
INSTALLED = {
    name: name.replace("CPU compatibility", "Installed package").replace("CPU on", "Installed package on")
    for name in PYTHONS
}
BUILD = "Build source archive, then wheel from that archive"
# One job per system compiles and tests the C loops, and the package jobs collect the files.
LOOPS = tuple(f"C loops for {system}" for system in
              ("ubuntu-24.04", "ubuntu-24.04-arm", "macos-latest", "windows-latest"))
COMPILE = "Compile this system's file and compare its scores with the PyTorch loops"
COLLECT = "Collect the compiled loops of every system"
TORCH_215 = "Exercise the installed wheel on Torch 2.15 CPU"
TORCH_213 = "Exercise the inclusive clamp boundary on Torch 2.13 CPU"
# The only main revision with the Torch 2.15 step before it logged INSTALLED_WHEEL.
TORCH_215_STEP_ONLY = "2e3c6877d30f416f13edb465ca9b5ca0592b4a1c"
TIE_INSTALL = "Check both clean installations and replay the alignment tie offline"
INSTALL = {
    "Check both clean installations without networking",
    TIE_INSTALL,
}
COSINE_CONTROL = "Record the two public 31-sample CPU controls and cosine sensitivity"
CPU_CONTROLS = {"Record the two public 31-sample CPU controls", COSINE_CONTROL}
# The last main commit before we adopted workflow-derived qualification.
LAST_PRE_BASELINE = "4f0452dce3e137f6fda849fe3c4ae0f1ce0a764b"
ALL_JOBS_MINIMUM = frozenset({
    "Stage pinned Python and dependencies",
    "Test the source tree without TorchMetrics",
    "Test the source tree",
    BUILD,
    TIE_INSTALL,
    COSINE_CONTROL,
})
PRIMARY_MINIMUM = ALL_JOBS_MINIMUM | {
    "Record the short and full directional checks",
    "Check the software citation and update policy",
    "Record CPU recurrence drift on the pinned diagnostic inputs",
    TORCH_213,
    TORCH_215,
    "Stage the independent alignment checker",
    "Compare the installed wheel, wrong move and restoration with Rust",
}
VERSION = dist.VERSION
SDIST, WHEEL = dist.ARCHIVES
FILES = set(dist.ARCHIVES)

_ZERO_FEATURES_SHA256 = hashlib.sha256(
    bytes(2 * 128 * 4) + struct.pack("<f", 0.0) + bytes(127 * 4)
).hexdigest()
_UNIQUE_FEATURES_SHA256 = hashlib.sha256(
    bytes(2 * 128 * 4) + struct.pack("<f", 1.0) + bytes(127 * 4)
).hexdigest()
_FIRST_31_REF_SHA256 = hashlib.sha256(struct.pack("<f", 0.75) + bytes(30 * 4)).hexdigest()
_FIRST_31_EST_SHA256 = hashlib.sha256(bytes(31 * 4)).hexdigest()
_TIE_OBS_KEYS = frozenset({
    "schema", "version", "python", "torch", "device", "module", "module_sha256", "rows", "waveform",
})
_TIE_ROW_KEYS = frozenset({
    "case", "shape", "reference_sha256", "estimate_sha256", "path", "diagnostic_path",
    "length", "terminal", "successors", "similarity", "distance",
})
_TIE_WAVEFORM_KEYS = frozenset({
    "case", "sample_rate", "reference_sha256", "estimate_sha256",
    "public_distance", "diagnostic_distance",
})
_TIE_EXPECTED_PATH = [[0, 0], [1, 1], [2, 2]]
_TIE_MUTANT_PATH = [[0, 0], [1, 1], [2, 1]]


def github(path):
    return subprocess.check_output(["gh", "api", f"repos/{REPO}/actions/{path}"])


def _is_finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _is_coord_pair(value):
    return isinstance(value, list) and len(value) == 2 and all(type(i) is int for i in value)


def _validate_tie_observation(obs, *, changed, key):
    if not isinstance(obs, dict) or set(obs) != _TIE_OBS_KEYS:
        raise ValueError(f"installed replay observation schema invalid: {key}")
    rows = obs["rows"]
    if not isinstance(rows, list) or len(rows) != 2 or not all(isinstance(r, dict) for r in rows):
        raise ValueError(f"installed replay requires two alignment rows: {key}")
    zero, unique = rows
    for row, name, expected_sha, expected_costs in (
        (zero, "zero-features-3x128", _ZERO_FEATURES_SHA256, [0, 0, 0]),
        (unique, "unique-features-3x128", _UNIQUE_FEATURES_SHA256, [0, 1, 1]),
    ):
        if set(row) != _TIE_ROW_KEYS:
            raise ValueError(f"installed replay row schema invalid ({name}): {key}")
        shape = row["shape"]
        if (
            row["case"] != name
            or not (isinstance(shape, list) and shape == [3, 128] and all(type(v) is int for v in shape))
            or row["reference_sha256"] != expected_sha
            or row["estimate_sha256"] != expected_sha
        ):
            raise ValueError(f"installed replay row identity differs ({name}): {key}")
        successors = row["successors"]
        if (
            not isinstance(successors, list)
            or len(successors) != 3
            or not all(_is_finite_number(v) for v in successors)
            or successors != expected_costs
        ):
            raise ValueError(f"installed replay successor costs invalid ({name}): {key}")
        path = row["path"]
        diagnostic_path = row["diagnostic_path"]
        terminal = row["terminal"]
        length = row["length"]
        if (
            not isinstance(path, list)
            or not isinstance(diagnostic_path, list)
            or len(path) != 3
            or path != diagnostic_path
            or not all(_is_coord_pair(pair) for pair in path)
            or type(length) is not int
            or length != len(path)
            or path[:2] != [[0, 0], [1, 1]]
            or not _is_coord_pair(terminal)
            or terminal != path[-1]
        ):
            raise ValueError(f"installed replay alignment path invalid ({name}): {key}")
        similarity = row["similarity"]
        distance = row["distance"]
        if not (_is_finite_number(similarity) and _is_finite_number(distance)
                and distance == 1 - similarity == 0):
            raise ValueError(f"installed replay distance/similarity invalid ({name}): {key}")

    if unique["path"] != _TIE_EXPECTED_PATH or unique["terminal"] != [2, 2]:
        raise ValueError(f"installed replay unique-features path invalid: {key}")
    expected_zero_path = _TIE_MUTANT_PATH if changed else _TIE_EXPECTED_PATH
    if zero["path"] != expected_zero_path or zero["terminal"] != expected_zero_path[-1]:
        if changed:
            raise ValueError(f"installed replay planted mutation did not change alignment output: {key}")
        raise ValueError(f"installed replay zero-features path invalid: {key}")

    wave = obs["waveform"]
    if not isinstance(wave, dict) or set(wave) != _TIE_WAVEFORM_KEYS:
        raise ValueError(f"installed replay waveform schema invalid: {key}")
    pub = wave["public_distance"]
    diag = wave["diagnostic_distance"]
    if (
        wave["case"] != "first-31"
        or type(wave["sample_rate"]) is not int
        or wave["sample_rate"] != 48_000
        or wave["reference_sha256"] != _FIRST_31_REF_SHA256
        or wave["estimate_sha256"] != _FIRST_31_EST_SHA256
        or not (_is_finite_number(pub) and _is_finite_number(diag) and 0 < pub == diag <= 1)
    ):
        raise ValueError(f"installed replay waveform observation invalid: {key}")


def check_installed_ties(lines, manifest):
    """Bind the installed observations to the job's own archive pair."""
    build = manifest["build"]
    artifacts = {item["filename"]: item for item in manifest["artifacts"]}
    expected = {("original", name) for name in FILES}
    if build["python"] == PYTHONS["CPU compatibility"]:
        expected.update({("changed", WHEEL), ("restored", WHEEL)})
    seen = {}
    for line in lines:
        if not line.startswith("INSTALLED_TIE "):
            continue
        row = json.loads(line.removeprefix("INSTALLED_TIE "))
        key = row["run"], row["archive_name"]
        if key not in expected or key in seen:
            raise ValueError(f"unexpected or duplicate installed replay: {key}")
        item = artifacts[row["archive_name"]]
        obs = row["observation"]
        if not isinstance(obs, dict):
            raise ValueError(f"installed replay observation must be a mapping: {key}")
        if (row["commit"], obs.get("schema"), obs.get("python"), obs.get("torch"), obs.get("module"),
            obs.get("version"), obs.get("device")) != (
            manifest["commit"], "installed-tie-v1", build["python"], build["packages"]["torch"],
            "torchzimtohrli/_alignment.py", VERSION, "cpu",
        ):
            raise ValueError(f"installed replay identity differs: {key}")
        # Only the deliberately changed wheel should have two different digests.
        changed = row["run"] == "changed"
        for actual, original in (
            (row["archive_sha256"], item["sha256"]),
            (obs.get("module_sha256"), item["module_sha256"]["_alignment.py"]),
        ):
            if not isinstance(actual, str) or not re.fullmatch("[0-9a-f]{64}", actual) or (actual != original) != changed:
                raise ValueError(f"installed replay digest mismatch: {key}")
        _validate_tie_observation(obs, changed=changed, key=key)
        seen[key] = obs
    if seen.keys() != expected:
        raise ValueError(f"missing installed replay: {sorted(expected - seen.keys())}")
    if seen["original", SDIST] != seen["original", WHEEL]:
        raise ValueError("original sdist and wheel observations differ")
    if ("changed", WHEEL) in seen:
        original_obs = seen["original", WHEEL]
        changed_obs = seen["changed", WHEEL]
        if (
            changed_obs["rows"][0]["path"] == original_obs["rows"][0]["path"]
            or changed_obs["rows"][0]["terminal"] == original_obs["rows"][0]["terminal"]
        ):
            raise ValueError("planted alignment mutation did not change alignment output")
        if (
            changed_obs["rows"][1] != original_obs["rows"][1]
            or changed_obs["waveform"] != original_obs["waveform"]
        ):
            raise ValueError("planted alignment mutation altered non-tie observations")
    if ("restored", WHEEL) in seen and seen["restored", WHEEL] != seen["original", WHEEL]:
        raise ValueError("restored wheel observation differs")
    return seen


def source_blob(ref, path):
    return subprocess.check_output(
        ["git", "--no-lazy-fetch", "cat-file", "blob", f"{ref}:{path}"],
        cwd=Path(__file__).resolve().parents[1],
    )


def requires_installed_gradient(ref):
    # The install step kept its name when the wheel probe was added.
    return b"INSTALLED_GRADIENT" in source_blob(ref, "tools/check_dist.py")


def check_installed_gradient(lines, manifest, required):
    rows = [json.loads(line.removeprefix("INSTALLED_GRADIENT "))
            for line in lines if line.startswith("INSTALLED_GRADIENT ")]
    build = manifest["build"]
    if not required or build["python"] != PYTHONS["CPU compatibility"]:
        if rows:
            raise ValueError("unexpected INSTALLED_GRADIENT receipt")
        return None
    if len(rows) != 1:
        raise ValueError("expected exactly one INSTALLED_GRADIENT receipt")
    row = rows[0]
    wheel = next(item for item in manifest["artifacts"] if item["filename"] == WHEEL)
    expected = {
        "commit": manifest["commit"], "wheel_sha256": wheel["sha256"],
        "python": build["python"], "torch": build["packages"]["torch"],
        "protocol": "directional-f32-v4", "case": "signs-96", "device": "cpu",
        "direction_sha256": "af9e0bca34fb027d42931072f757d030c5adb4db8548e2c66cd2b946b95aa3ff",
        "verdict": "PASS", "directional_verdict": "AGREEMENT",
    }
    for key, value in expected.items():
        if row[key] != value:
            raise ValueError(f"INSTALLED_GRADIENT {key} differs")
    # Only the finest step and the decrease survive in the installed log.
    fine = row["finest"]
    h, eps = 2**-11, 2**-23
    slope, projection, budget = fine["slope"], fine["projection"], fine["budget"]
    if not (fine["h"] == h and all(type(x) is float and math.isfinite(x)
                                   for x in (slope, projection, budget))
            and budget == 2 * eps / h + 0.005 * abs(slope)
            and abs(slope) > 4 * budget and abs(projection - slope) <= budget):
        raise ValueError("INSTALLED_GRADIENT finest step contradicts AGREEMENT")
    decrease = row["decrease"]
    if type(decrease) is not float or not math.isfinite(decrease) or decrease <= 8 * eps:
        raise ValueError("INSTALLED_GRADIENT decrease contradicts PASS")
    return row


def check_manifest(log, ref, python, *, expected_lock_sha256, tie_replay=False, gradient_replay=False):
    # The distribution checker prints a detached digest followed by indented JSON.
    lines = [line.partition(" ")[2] for line in log.decode().splitlines()]
    markers = [i for i, line in enumerate(lines) if re.fullmatch(r"[0-9a-f]{64}  manifest\.json", line)]
    if len(markers) != 1:
        raise ValueError("expected one detached distribution manifest")
    index = markers[0]
    source = "\n".join(lines[index + 1:])
    manifest, end = json.JSONDecoder().raw_decode(source)
    digest = hashlib.sha256((source[:end] + "\n").encode()).hexdigest()
    if digest != lines[index][:64]:
        raise ValueError("distribution manifest digest differs")
    if (manifest["schema"], manifest["commit"], manifest["build"]["python"]) != (
        "torchzimtohrli-distributions-v1", ref, python
    ):
        raise ValueError("manifest schema, commit or interpreter differs")
    if manifest.get("uv_lock_sha256") != expected_lock_sha256:
        raise ValueError(f"Python {python}: manifest uv_lock_sha256 missing or differs from {ref}:uv.lock")
    artifacts = manifest["artifacts"]
    if len(artifacts) != 2 or {item["filename"] for item in artifacts} != FILES:
        raise ValueError("wheel and sdist required")
    for item in artifacts:
        counts = item["installed_tests"]
        if not all(type(counts.get(k)) is int and counts[k] > 0 for k in ("test_api", "test_metric", "test_wav")):
            raise ValueError(f"missing installed tests for {item['filename']}")
        if not re.fullmatch("[0-9a-f]{64}", item["sha256"]):
            raise ValueError(f"invalid SHA-256 for {item['filename']}")
    if tie_replay:
        check_installed_ties(lines, manifest)
    return {"manifest_sha256": digest, "archives": {i["filename"]: i["sha256"] for i in artifacts},
            "installed_tests": {i["filename"]: i["installed_tests"] for i in artifacts},
            "module_counts": {i["filename"]: len(i["module_sha256"]) for i in artifacts},
            "installed_tie_checked": tie_replay,
            "installed_gradient": check_installed_gradient(lines, manifest, gradient_replay)}


def check_compatibility(log, ref, receipt, lock):
    lines = (line.partition(" ")[2] for line in log.decode().splitlines())
    rows = [json.loads(line.removeprefix("INSTALLED_WHEEL "))
            for line in lines if line.startswith("INSTALLED_WHEEL ")]
    if len(rows) != 1:
        raise ValueError("expected exactly one INSTALLED_WHEEL receipt")
    row = rows[0]
    # The step syncs the metrics extra from the commit's lock before replacing Torch.
    torchmetrics, = (p["version"] for p in tomllib.loads(lock.decode())["package"] if p["name"] == "torchmetrics")
    expected = {
        "commit": ref, "python": PYTHONS["CPU compatibility"], "torch": "2.15.0+cpu",
        "torchmetrics": torchmetrics, "module_count": receipt["module_counts"][WHEEL],
        "manifest_sha256": receipt["manifest_sha256"], "wheel_sha256": receipt["archives"][WHEEL],
        "installed_tests": receipt["installed_tests"][WHEEL],
    }
    for key, value in expected.items():
        if row[key] != value:
            raise ValueError(f"INSTALLED_WHEEL {key} differs")
    return row


_YAML_BLOCK_SCALAR = re.compile(r"^[|>][+-]?\d*(?:\s+#.*)?$")
_YAML_KEY_VALUE = re.compile(r"^([A-Za-z0-9_-]+)\s*:\s*(.*)$")
_PY_EQ_COND = re.compile(r"^matrix\.python\s*==\s*(['\"])([^'\"]+)\1$")
_PY_NE_COND = re.compile(r"^matrix\.python\s*!=\s*(['\"])([^'\"]+)\1$")
_PY_STARTSWITH_COND = re.compile(r"^startsWith\(\s*matrix\.python\s*,\s*(['\"])([^'\"]+)\1\s*\)$")


def _unquote_yaml_value(raw):
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        inner = value[1:-1]
        return inner.replace("''", "'") if value[0] == "'" else inner
    return re.sub(r"\s+#.*$", "", value).strip()


def _parse_ci_steps(workflow_text, job="cpu"):
    """Extract ordered (name, if_condition) entries for the steps of one job from ci.yml."""
    lines = workflow_text.splitlines()
    state = "root"
    job_indent = None
    steps_indent = None
    step_indent = None
    block_indent = None
    steps = []
    current = None

    def assign(target, text, key_indent):
        nonlocal block_indent
        match = _YAML_KEY_VALUE.match(text)
        if not match:
            raise ValueError(f"unsupported ci.yml step line: {text!r}")
        key, raw_val = match.groups()
        if key in target:
            raise ValueError(f"duplicate ci.yml step key: {key}")
        stripped_val = raw_val.strip()
        if _YAML_BLOCK_SCALAR.fullmatch(stripped_val):
            target[key] = "<block>"
            block_indent = key_indent
        else:
            target[key] = _unquote_yaml_value(raw_val)

    for line in lines:
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line[indent:]
        if block_indent is not None:
            if indent > block_indent:
                continue
            block_indent = None
        if stripped.startswith("#"):
            continue
        if state == "root":
            if indent == 0 and re.fullmatch(r"jobs:\s*(?:#.*)?", stripped):
                state = "jobs"
        elif state == "jobs":
            if indent == 0:
                break
            if job_indent is None:
                job_indent = indent
            if indent == job_indent and re.fullmatch(rf"{job}:\s*(?:#.*)?", stripped):
                state = "job"
        elif state == "job":
            if indent <= job_indent:
                break
            if re.fullmatch(r"steps:\s*(?:#.*)?", stripped):
                steps_indent = indent
                state = "steps"
        elif state == "steps":
            if indent <= steps_indent:
                break
            if step_indent is None:
                if not stripped.startswith("- "):
                    raise ValueError(f"malformed jobs.{job}.steps in ci.yml")
                step_indent = indent
            if indent == step_indent and stripped.startswith("- "):
                current = {}
                steps.append(current)
                assign(current, stripped[2:], step_indent + 2)
            elif current is not None and indent == step_indent + 2:
                assign(current, stripped, indent)
            elif current is not None and indent > step_indent + 2:
                continue
            else:
                raise ValueError("unexpected indentation in ci.yml steps")

    if state != "steps" or not steps:
        raise ValueError(f"missing jobs.{job}.steps in ci.yml")
    named = []
    seen = set()
    for step in steps:
        name = step.get("name")
        if "run" in step and not name:
            raise ValueError("ci.yml contains an unnamed run step")
        if not name:
            continue
        if name == "<block>" or name in seen:
            raise ValueError(f"invalid or duplicate step name in ci.yml: {name!r}")
        if step.get("continue-on-error", "false").lower() != "false":
            raise ValueError(f"continue-on-error is forbidden for qualification step: {name!r}")
        seen.add(name)
        cond = step.get("if")
        if cond == "<block>":
            raise ValueError(f"unsupported multiline condition for ci.yml step: {name!r}")
        named.append((name, cond))
    if not named:
        raise ValueError("no named qualification steps found in ci.yml")
    return named


def _step_applies_to_python(condition, python):
    if condition is None:
        return True
    expr = condition.strip()
    if expr.startswith("${{") and expr.endswith("}}"):
        expr = expr[3:-2].strip()
    if match := _PY_EQ_COND.fullmatch(expr):
        return python == match.group(2)
    if match := _PY_NE_COND.fullmatch(expr):
        return python != match.group(2)
    if match := _PY_STARTSWITH_COND.fullmatch(expr):
        return python.startswith(match.group(2))
    raise ValueError(f"unsupported ci.yml step condition: {condition!r}")


def _predates_baseline(ref):
    # Missing or shallow history cannot grant a historical exemption.
    return subprocess.run(
        ["git", "--no-lazy-fetch", "merge-base", "--is-ancestor", ref, LAST_PRE_BASELINE],
        cwd=ROOT, stderr=subprocess.DEVNULL,
    ).returncode == 0


def workflow_required_steps(workflow_text, *, ref=None):
    """Derive the exact required qualification steps per job from ci.yml."""
    # A whole job that may fail would let the run succeed. _parse_ci_steps checks the single steps.
    for value in re.findall(r"""^    ['"]?continue-on-error['"]?\s*:(.*)$""", workflow_text, re.MULTILINE):
        if _unquote_yaml_value(value).lower() != "false":
            raise ValueError("continue-on-error is forbidden for a whole job")
    source_steps = _parse_ci_steps(workflow_text)
    split = re.search(r"^  installed:", workflow_text, re.MULTILINE)
    package_steps = _parse_ci_steps(workflow_text, "installed") if split else source_steps
    historical = ref is not None and _predates_baseline(ref)
    required = {}
    for job_name, python in PYTHONS.items():
        source, steps = (
            tuple(step_name for step_name, cond in named if _step_applies_to_python(cond, python))
            for named in (source_steps, package_steps)
        )
        if BUILD not in steps:
            raise ValueError(f"{job_name}: ci.yml missing required build step {BUILD!r}")
        if sum(step in INSTALL for step in steps) != 1 or (split and INSTALL.intersection(source)):
            raise ValueError(f"{job_name}: ci.yml must define exactly one installation step")
        if not historical:
            minimum = PRIMARY_MINIMUM if job_name == "CPU compatibility" else ALL_JOBS_MINIMUM
            missing = minimum.difference(source, steps)
            if missing:
                raise ValueError(f"{job_name}: missing qualification steps: {sorted(missing)}")
        required[job_name] = source
        if split:
            required[INSTALLED[job_name]] = steps
    if (COLLECT in required.get("Installed package", ())) != bool(re.search(r"^  loops:", workflow_text, re.MULTILINE)):
        raise ValueError("ci.yml must compile the C loops and collect them, or do neither")
    if COLLECT in required.get("Installed package", ()):
        steps = _parse_ci_steps(workflow_text, "loops")
        if (COMPILE, None) not in steps:
            raise ValueError(f"ci.yml missing required step {COMPILE!r}")
        required |= dict.fromkeys(LOOPS, tuple(name for name, _ in steps))
    return required


def check_steps(job, required_steps):
    """Require one successful step per applicable check from the reviewed ci.yml."""
    name = job["name"]
    if job["conclusion"] != "success":
        raise ValueError(f"{name}: completed job required")

    def passed(choices):
        matches = [step for step in job["steps"] if step["name"] in choices]
        if len(matches) != 1:
            raise ValueError(f"{name}: expected exactly one step from {sorted(choices)}")
        step = matches[0]
        if step["conclusion"] != "success":
            raise ValueError(f"{name}: {step['name']} did not pass")
        return step

    if not required_steps or len(set(required_steps)) != len(required_steps):
        raise ValueError(f"{name}: invalid required_steps list")
    for label in required_steps:
        passed({label})
    if CPU_CONTROLS.intersection(required_steps):
        passed(CPU_CONTROLS)
    return passed


def installation_log(job, *, required_steps):
    """Check the steps of a job that installs the archives, and name the log of that step."""
    name = job["name"]
    if len(INSTALL.intersection(required_steps)) != 1:
        raise ValueError(f"{name}: expected exactly one installation step in required_steps")
    install = check_steps(job, required_steps)(INSTALL)
    return f"{name}/{install['number']}_{install['name']}.txt"


def step_log(logs, entry):
    if entry in logs.namelist():
        return logs.read(entry)
    # GitHub also serves archives with just a combined log per job.
    job = re.escape(entry.partition("/")[0])
    paths = [p for p in logs.namelist() if re.fullmatch(rf"\d+_{job}\.txt", p)]
    if len(paths) != 1:
        raise ValueError(f"expected one job log for {entry}")
    start = b'work="$RUNNER_TEMP/torch-compat"' if entry.endswith(f"_{TORCH_215}.txt") else b'python_path="'
    groups = logs.read(paths[0]).split(b" ##[group]Run ")[1:]
    matches = [group for group in groups if group.startswith(start)]
    if len(matches) != 1:
        raise ValueError(f"expected one command for {entry}")
    return matches[0]


def check_run(run, ref):
    if (run["head_sha"], run["head_branch"], run["event"], run["path"],
        run["repository"]["full_name"], run["head_repository"]["full_name"]) != (
        ref, "main", "push", ".github/workflows/ci.yml", REPO, REPO
    ):
        raise ValueError("expected the product CI push on main at the requested commit")
    if run["status"] != "completed":
        print("PENDING", run["html_url"])
        return 3
    if run["conclusion"] != "success":
        raise ValueError(f"{run['html_url']} concluded {run['conclusion']}")
    attempt = f"runs/{run['id']}/attempts/{run['run_attempt']}"
    jobs = json.loads(github(attempt + "/jobs"))
    names = sorted(j["name"] for j in jobs["jobs"])
    split = [*PYTHONS, *INSTALLED.values()]
    if jobs["total_count"] != len(names) or names not in (sorted(PYTHONS), sorted(split), sorted([*split, *LOOPS])):
        raise ValueError("incomplete or unexpected Python job matrix")
    receipts = {}
    lock = source_blob(ref, "uv.lock")
    lock_sha256 = hashlib.sha256(lock).hexdigest()
    required_by_job = workflow_required_steps(source_blob(ref, ".github/workflows/ci.yml").decode(), ref=ref)
    if names != sorted(required_by_job):
        raise ValueError("incomplete or unexpected Python job matrix")
    gradient_replay = requires_installed_gradient(ref)
    torch_215 = any(TORCH_215 in steps for steps in required_by_job.values())
    pythons = PYTHONS | {INSTALLED[name]: python for name, python in PYTHONS.items()}
    with zipfile.ZipFile(io.BytesIO(github(attempt + "/logs"))) as logs:
        for job in jobs["jobs"]:
            name = job["name"]
            if not INSTALL.intersection(required_by_job[name]):
                check_steps(job, required_by_job[name])
                continue
            entry = installation_log(job, required_steps=required_by_job[name])
            receipts[name] = check_manifest(
                step_log(logs, entry), ref, pythons[name], tie_replay=entry.endswith(f"_{TIE_INSTALL}.txt"),
                expected_lock_sha256=lock_sha256, gradient_replay=gradient_replay,
            )
            if TORCH_215 in required_by_job[name] and ref != TORCH_215_STEP_ONLY:
                step, = (s for s in job["steps"] if s["name"] == TORCH_215)
                log = step_log(logs, f"{name}/{step['number']}_{TORCH_215}.txt")
                receipts[name]["torch_215"] = check_compatibility(log, ref, receipts[name], lock)
    print(json.dumps({"ref": ref, "run": run["html_url"], "attempt": run["run_attempt"],
                      "uv_lock_sha256": lock_sha256, "torch_215_step_checked": torch_215,
                      "package_checks": receipts}, indent=2))
    print("PASS hosted package rehearsal. Candidate retention, independent qualification and publication require separate evidence.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True, help="full lowercase commit SHA")
    parser.add_argument("--run", type=int, help="specific CI run ID (default: latest main push at the SHA)")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.ref) or (args.run is not None and args.run < 1):
        parser.error("supply a full lowercase commit SHA and a positive run ID")
    try:
        run_id = args.run
        if run_id is None:
            runs = json.loads(github(f"workflows/ci.yml/runs?branch=main&event=push&head_sha={args.ref}&per_page=1"))
            if not runs["workflow_runs"]:
                print("BLOCKED no hosted main CI run at this SHA")
                return 2
            run_id = runs["workflow_runs"][0]["id"]
        return check_run(json.loads(github(f"runs/{run_id}")), args.ref)
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"BLOCKED package rehearsal evidence unavailable: {exc}", file=sys.stderr)
        return 2
    except (KeyError, TypeError, ValueError, zipfile.BadZipFile) as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
