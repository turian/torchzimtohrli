# /// script
# requires-python = ">=3.11"
# dependencies = ["PyYAML==6.0.4"]
# ///
"""Sync the project citation or print BibTeX for a committed revision."""
import argparse
from datetime import date
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tomllib

import yaml

ROOT = Path(__file__).resolve().parents[1]
CFF = ROOT / "CITATION.cff"
README = ROOT / "README.md"
START, END = "<!-- citation:start -->", "<!-- citation:end -->"


def check_schema(path, text):
    """Check the full CFF document, including nested references, in CI."""
    import fastjsonschema

    schema = path.read_bytes()
    if hashlib.sha256(schema).hexdigest() != "0b8d22140da702d766df318dcff3a91af2f39521298dcf36d76315fd99cc169b":
        raise SystemExit("Unexpected CFF 1.2.0 schema digest.")
    validate = fastjsonschema.compile(json.loads(schema), use_default=False)
    # YAML dates become ISO strings in the schema's JSON representation.
    document = json.loads(json.dumps(yaml.safe_load(text), default=date.isoformat))
    validate(document)
    try:
        validate(dict(document, authors=[{"family-names": 42}]))
    except fastjsonschema.JsonSchemaValueException:
        print("CFF 1.2.0 passed and rejected a numeric family name.")
    else:
        raise SystemExit("The invalid author passed schema validation.")


def citation(text, revision):
    data = yaml.safe_load(text)
    name, url = data["title"], data["repository-code"]
    if data["type"] != "software" or url != f"https://github.com/turian/{name}":
        raise SystemExit("Expected a software citation with the project URL.")
    author, = data["authors"]
    family, given = author["family-names"], author["given-names"]
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    if name != project["name"] or [{"name": f"{given} {family}"}] != project["authors"]:
        raise SystemExit("Check the project name and author in CITATION.cff.")
    version = project["version"]
    if version != data.get("version"):
        if data.get("date-released") or data.get("doi"):
            raise SystemExit("Review the release date and DOI before changing versions.")
        # Only update the software version. Preserve nested references and formatting.
        text = re.sub(r'^version:.*$', f'version: "{version}"', text, flags=re.MULTILINE)
        if yaml.safe_load(text).get("version") != version:
            raise SystemExit("Expected a top-level version in CITATION.cff.")
    fields = {"author": f"{family}, {given}", "title": "{" + name + "}"}
    if version:
        fields["version"] = version
    if revision:
        if git("status", "--porcelain", "--untracked-files=no"):
            raise SystemExit("Commit tracked changes before citing this checkout.")
        sha, day = git("show", "-s", "--format=%H %cs", "HEAD").split()
        fields.update(year=day[:4], note=f"Git commit {sha}")
        url += "/tree/" + sha
    elif data.get("date-released"):
        fields["year"] = date.fromisoformat(str(data["date-released"])).year
        if data.get("doi"):
            fields["doi"] = data["doi"]
    else:
        fields["note"] = "Development snapshot"
    fields["url"] = url
    entries = ",\n".join(f"  {key} = {{{value}}}" for key, value in fields.items())
    return text, "@software{turian_" + name + ",\n" + entries + "\n}"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="refresh citation metadata and README")
    mode.add_argument("--check", action="store_true", help="fail on stale checked-in citations")
    mode.add_argument("--bibtex", action="store_true", help="cite the current committed revision")
    parser.add_argument("--schema", type=Path, help="validate against the pinned CFF schema in CI")
    args = parser.parse_args()
    original = CFF.read_text(encoding="utf-8")
    if args.schema:
        check_schema(args.schema, original)
    updated, bib = citation(original, args.bibtex)
    if args.bibtex:
        print(bib)
        return
    readme = README.read_text(encoding="utf-8")
    if readme.count(START) != 1 or readme.count(END) != 1 or readme.index(END) < readme.index(START):
        raise SystemExit("Expected one marked citation block in README.md")
    block = f"{START}\n```bibtex\n{bib}\n```\n{END}"
    expected = readme[:readme.index(START)] + block + readme[readme.index(END) + len(END):]
    if args.write:
        if updated != original:
            CFF.write_text(updated, encoding="utf-8")
        if expected != readme:
            README.write_text(expected, encoding="utf-8")
    elif (updated, expected) != (original, readme):
        raise SystemExit("Stale software citation. Run uv run --script tools/citation.py --write")


if __name__ == "__main__":
    main()
