# /// script
# requires-python = ">=3.11"
# dependencies = ["PyYAML==6.0.4"]
# ///
"""Check update policy offline, or query OSV for the public versions in this tree."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tomllib
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def inventory(root):
    import yaml

    config = yaml.safe_load((root / ".github/dependabot.yml").read_bytes())
    expected = {("github-actions", "/")}
    packages, actions = set(), set()
    if (root / "rust-toolchain.toml").exists():
        expected.add(("rust-toolchain", "/"))
    if (root / "pyproject.toml").exists():
        expected.add(("uv", "/"))
        project = tomllib.loads((root / "pyproject.toml").read_text())
        require(project["tool"]["uv"]["exclude-newer"] == "14 days", "Check the uv cutoff")
        require((root / "uv.lock").is_file(), "Missing uv.lock")
        for tool in project["build-system"]["requires"]:
            name, version = tool.split("==")
            packages.add(("PyPI", name.replace("_", "-"), version))

    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    for filename in filter(None, files):
        path = root / filename
        if path.name == "Cargo.toml":
            manifest = tomllib.loads(path.read_text())
            if manifest.get("dependencies"):
                require(path.with_name("Cargo.lock").is_file(), f"Missing Cargo.lock for {filename}")
        elif path.name in ("uv.lock", "Cargo.lock"):
            for item in tomllib.loads(path.read_text())["package"]:
                source = item.get("source", {})
                if path.name == "Cargo.lock" and isinstance(source, str) and source.startswith("registry+"):
                    directory = "/" if path.parent == root else "/" + path.parent.relative_to(root).as_posix()
                    expected.add(("cargo", directory))
                    packages.add(("crates.io", item["name"], item["version"]))
                elif isinstance(source, dict) and "registry" in source:
                    packages.add(("PyPI", item["name"], item["version"].split("+")[0]))
        elif path.name in ("requirements.lock", "seabass.lock"):
            rows = re.findall(r"(?m)^([\w.-]+)==([\w.+-]+)", path.read_text())
            require(rows, f"No pinned versions in {filename}")
            packages.update(("PyPI", name, v.split("+")[0]) for name, v in rows)
        elif filename.startswith((".github/workflows/", ".github/actions/")) and path.suffix in (".yaml", ".yml"):
            text = path.read_text()
            workflow = yaml.safe_load(text)
            jobs = list(workflow.get("jobs", {}).values()) + [workflow.get("runs", {})]
            for step in [*jobs, *(s for job in jobs for s in job.get("steps", []))]:
                ref = step.get("uses", "")
                if not ref or ref.startswith("./"):
                    continue
                match = re.fullmatch(r"([\w.-]+/[\w.-]+)@([0-9a-f]{40})", ref)
                require(match, f"Expected a pinned action in {filename}")
                actions.add(match.groups())
                if ref.startswith("astral-sh/setup-uv@"):
                    packages.add(("PyPI", "uv", step["with"]["version"]))
            packages.update(("PyPI", name.lower(), v) for name, v in re.findall(r"--with ([\w-]+)==([\w.]+)", text))
        elif path.name in ("citation.py", "cuda_audit.py", "dependencies.py", "modal_cuda.py", "modal_fuzz.py", "multigpu_audit.py"):
            header = path.read_text().split("# /// script\n", 1)[1].split("# ///", 1)[0]
            inline = tomllib.loads("\n".join(line.removeprefix("# ") for line in header.splitlines()))
            for spec in inline["dependencies"]:
                name, version = spec.split("==")
                packages.add(("PyPI", name.lower(), version))

    # Both the command in use and every setup action must agree with the Makefile.
    current = subprocess.check_output(["uv", "--version"], text=True).split()[1]
    require({v for e, n, v in packages if (e, n) == ("PyPI", "uv")} == {current},
            "Align the installed uv and setup-uv versions")
    updates = config["updates"]
    actual = {(entry["package-ecosystem"], entry["directory"]) for entry in updates}
    require(actual == expected and len(actual) == len(updates), f"Expected update coverage {sorted(expected)}")
    for entry in updates:
        require(entry.get("cooldown") == {"default-days": 14}, "Expected a 14-day cooldown")
        require(entry["schedule"]["interval"] == "weekly", "Expected weekly proposals")
        for group in entry.get("groups", {}).values():
            require(group.get("applies-to") == "version-updates", "Keep security proposals separate")
    require(packages and actions, "Empty dependency inventory")
    require(len(actions) == len({repo for repo, _ in actions}), "Align action pins across workflows")
    return packages, actions


def _next_link(header):
    if not header:
        return None
    for match in re.finditer(r"<([^>]+)>([^,]*)", header):
        if re.search(r';\s*rel=(?:"next"|next)(?:\s*;|\s*$)', match.group(2)):
            return match.group(1)
    return None


def _github_tags(name):
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "torchzimtohrli-dependencies-audit",
    }
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    url = f"https://api.github.com/repos/{name}/tags?per_page=100"
    tags = []
    seen = set()
    while url is not None:
        require(url.startswith("https://api.github.com/"), f"Unexpected GitHub pagination URL: {url}")
        require(url not in seen, f"Repeated GitHub pagination URL: {url}")
        seen.add(url)
        req = Request(url, headers=headers)
        with urlopen(req, timeout=30) as response:
            page = json.load(response)
            require(isinstance(page, list), f"Unexpected GitHub tags response for {name}")
            tags.extend(page)
            url = _next_link(response.headers.get("Link"))
    return tags


def audit(packages, actions):
    # Map the immutable action commits to public release versions, ignoring inline comments.
    for name, sha in sorted(actions):
        tags = _github_tags(name)
        versions = {t["name"][1:] for t in tags if t["commit"]["sha"] == sha
                    and re.fullmatch(r"v\d+\.\d+\.\d+", t["name"])}
        require(len(versions) == 1, f"Check the release tag for {name}@{sha}")
        packages.add(("GitHub Actions", name, versions.pop()))
    rows = sorted(packages)
    queries = [{"package": {"ecosystem": e, "name": n}, "version": v} for e, n, v in rows]
    req = Request("https://api.osv.dev/v1/querybatch", json.dumps({"queries": queries}).encode(),
                  {"Content-Type": "application/json"})
    with urlopen(req, timeout=30) as response:
        results = json.load(response)["results"]
    require(isinstance(results, list) and len(results) == len(rows), "Incomplete OSV response")
    for result in results:
        require(isinstance(result, dict) and not result.keys() - {"vulns"}
                and isinstance(result.get("vulns", []), list), "Unexpected or paginated OSV response")
    findings = [{"package": row, "ids": [v["id"] for v in result["vulns"]]}
                for row, result in zip(rows, results, strict=True) if result.get("vulns")]
    print(json.dumps({"versions": len(rows), "matches": findings}, indent=2))
    return bool(findings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="query GitHub tags and OSV")
    args = parser.parse_args()
    packages, actions = inventory(ROOT)
    if args.audit:
        raise SystemExit(int(audit(packages, actions)))
    print(f"Update policy passed for {len(packages)} package versions and {len(actions)} action pins")
