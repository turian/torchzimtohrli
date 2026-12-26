# torchzimtohrli agent notes

- For what the project is and where it stands, read [README.md](README.md) and
  [docs/omnibus.md](docs/omnibus.md). Read the omnibus first, then the open issues.
- The global agent notes (turian/dotfiles `dot_claude/AGENTS.md`) apply too. This file adds only
  this repo's rules.

## Read before the relevant task

| Task | Where to start |
| --- | --- |
| Change the scorer or input handling | [T01 · Public contract](https://github.com/turian/torchzimtohrli/issues/2) and [V05 · Reference profiles](https://github.com/turian/verifyzimtohrli/issues/15) |
| Change state, alignment or batching | [T09 · Alignment walk](https://github.com/turian/torchzimtohrli/issues/5), [T13 · Batch independence](https://github.com/turian/torchzimtohrli/issues/7) and [T15 · Chunk boundaries](https://github.com/turian/torchzimtohrli/issues/13) |
| Make a gradient or speed claim | [T16 · Waveform derivatives](https://github.com/turian/torchzimtohrli/issues/8) and [T18 · Matched benchmarks](https://github.com/turian/torchzimtohrli/issues/11) |
| Package or release a wheel | [T21 · Installed artifacts](https://github.com/turian/torchzimtohrli/issues/10) and [V20 · Independent qualification](https://github.com/turian/verifyzimtohrli/issues/9) |

## Development and review

- **DO: Keep Python observers for paired verification in the Torch repository, outside the package.**
  Pin the observer independently of the installed wheel. Give it inputs only.
  Keep independent expectations, tolerances, mutations and verdicts in the verifier.
- **DO: Treat torchzimtohrli and torch2fmodel as sibling repositories with shared tooling.** File each issue about shared tooling (CI, packaging, release, dependencies, security or test harnesses) in both repositories, linked to each other, and port the fix to both. Keep an issue about one model alone, such as its proofs or publication, in that model's repository.
- **DO: Try every bug on the sibling package.** When we find or fix a bug in one package or its verifier, run its failing example against the sibling, and add the check to both verifiers when it applies. Otherwise record `Sibling probe: not applicable, because …` in the pull request.
- **DO: Match release versions within each pair.** Use the same release version for the PyTorch package and its companion verifier.
- **DO: Name the standard that makes a public feature correct, and ship the feature only when it meets that standard.**
  - **Scores** follow a pinned reference implementation, or a published definition with reference outputs we can check. Our own reading of a paper, even with passing tests, is research and stays out of the package, including under `experimental`.
  - **Gradients** follow mathematics. The default gradient is the derivative of the score we ship, checked against finite differences where the score is differentiable. It needs no reference implementation. A gradient altered to help training is a surrogate: name it as one, keep it off by default and show evidence on real audio.
  - When the reference has a blind spot, report it plainly instead of inventing a replacement score.
  - Treat merging into the package as a decision to release.
- **DO: Compare the first differing operation.** Replay the same operands. Check frame
  coordinates, state, scaling, alignment and per-channel distances before the final reduction.
  For example, two equal-length clips can follow different alignment paths.
- **DO: Exercise the public caller.** Compare each example alone and in a permuted batch.
  For a derivative claim, run backward and check the selected path on both perturbations.
  A smaller distance establishes a numerical change. It does not establish listener preference.
- **DO: Keep the runtime independent.** Use pinned verification data in checks. Exercise the
  installed wheel outside both checkouts.
- **DO: Check the scope of proof claims.** Link the companion verifier’s independent theorem
  statement, allowed axioms and kernel replay. Check that a provable weakening is rejected.
  Name the pinned implementation and exercise the public PyTorch caller separately.
- **DO: Distinguish observed execution from inference.** Label planned reads and recomputed decisions explicitly. Claim that an operation executed only when we observed it in the actual caller.
- **DO: Choose evidence that can distinguish a real mistake.** Use executable tests for concrete examples. Add or keep a Lean proof when it establishes a useful general property, rules out a plausible design, connects an implementation to its specification, or supports such a result. Explain the claim and assumptions in plain English, identify what could still go wrong in the caller, and test that link where possible. Remove redundant proofs after checking dependencies and preserving useful witnesses and negative controls in executable tests. Record what coverage remains in the PR.
- **DO: Turn every numerical, correctness, security or verifier-soundness bug into a permanent claim in the companion verifier, probe the pinned upstream reference when a counterpart exists, and record what we tried.** Add a compact deterministic Rust check with a planted-mistake negative control in the companion verifier; keep PR CI fast by placing micro-witnesses in existing jobs and heavier sweeps or replays out of PR CI on approved remote compute. When an upstream counterpart exists, **probe bidirectionally**: replay a witness from our PyTorch or verifier code against the pinned reference, and replay any witness discovered in a pinned reference against our PyTorch implementations (CPU and CUDA) to classify whether both sides break similarly (implementation-only bug, shared upstream defect, upstream-only defect, or perturbation fragility); otherwise record `Reference probe: not applicable, because …`. State the tool, witness, reference outcome and new claim in the fix PR body (linking the companion verifier PR when separate); for security bugs, keep the witness and reference outcome in the private advisory and link to it from the PR.
- **DO: Label bug severity and record pinned-reference findings in the companion verifier.** Tag bug issues and PRs with `severity:critical`, `severity:high`, `severity:medium`, or `severity:low`, and summarize user-visible Torch bug fixes thoroughly in each GitHub Release rather than adding a per-PR markdown ledger. Record pinned-reference bugs, quirks, and their bidirectional PyTorch status in the companion verifier's `docs/reference-bugs.md` (keeping un-disclosed security exploit witnesses private).

## Where things run

- **DO: Use native PyTorch and run project Python with uv (`uv run --locked`).**
  Keep `uv.lock` in sync with `pyproject.toml`. Use `uv lock` for local resolution once
  the project is configured.
- **DO: Run checks on devboxes, not the laptop.** Use GitHub-hosted Actions for CI and devboxes
  for heavy work. Check [the Makefile](Makefile) for available entry points.

## Writing and review

- **DO: Write our repository and package names in lowercase, even at the start of a sentence.** Preserve the exact case of code identifiers, file paths and environment variables.
- **DO: Name tasks, claims, checks, issues and findings in plain English with full links instead of opaque letter-number tracking codes.** Use descriptive plain-English titles and labels in new docs, `AGENTS.md`, release notes, issue titles, comments and code; retain only external technical standards (`SHA-256`, `IEEE-754`, `f32`, `PCM16`, GPU SKUs, version tags, GitHub issue/PR links), identifiers defined outside these repositories (governance, advisory and upstream IDs), and existing keys matched by code, receipts or frozen documents.
- **DO: Use GitHub Releases as the changelog; do not add a `CHANGELOG.md` or repeat install boilerplate.** Start with a one-line link to the paired release, group changes into thematic bullets with merged PR links, keep internal security-advisory labels and internal tracking codes out of public notes, add a short plain-English `Verification` summary including measured release/verification speed highlights when notable (and in annotated tag messages), include a compact `SHA-256` block for product archives, and end with the GitHub `Full Changelog` compare link when a previous tag exists.
- **DO: Write Markdown in the scientific “we”.** Explain the question, evidence and limitations
  in reading order. Describe disagreements through their technical consequences. Keep review
  names and chronological work logs out of the narrative.
- **DO: Use a separate Claude Code subagent as the PR judge.** Select the latest Claude
  Opus (`model: opus`) and set `effort: xhigh` on the subagent. Confirm the resolved model
  and effort. If either is unavailable, leave the PR unmerged.
- **DO: Follow the [rjwalters/loom judging process](https://github.com/2AMLogic/loom/blob/3d42b09cd181756addc2e977a4b07f13d00c49ca/defaults/.agents/skills/loom-judge/SKILL.md).**
  We can run the review directly in Claude Code without installing or running Loom.
  Read the requirement, inspect the exact diff, check executed tests and unresolved threads,
  and record the verdict against the reviewed commit. Recheck the head before merging.
