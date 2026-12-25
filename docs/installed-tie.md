# Can an installed wheel take the wrong path and still score zero?

Yes. On the tie below, changing one comparison in the installed selector moves
the path while the distance stays zero, so our regression checks the path
itself.

We use the [three-frame tie](https://github.com/turian/verifyzimtohrli/blob/1705c1bfe47f80da0ed3ca3aa2e1d6c7a96262d6/tests/mutations.rs#L155-L164)
to check one decision in the [installed selector](https://github.com/turian/torchzimtohrli/blob/5fd588f44533256b16a28928c00f890d60b30374/src/torchzimtohrli/_alignment.py#L79-L94).
We supply two identical arrays of three frames and 128 float32 features.
The walk starts at (0, 0) and moves to (1, 1). We read the next costs
in diagonal, reference-only and estimate-only order.

| Supplied features on each side | Successor costs | Expected last pair |
| --- | --- | --- |
| All zero | 0, 0, 0 | (2, 2) |
| Only bin 0 of frame 2 equals one | 0, 1, 1 | (2, 2) |

With all zeros, the diagonal wins the tie. Changing `down < diagonal` to
`down <= diagonal` advances only the reference and stops at (2, 1).
Both walks have length three and distance zero. The [regression test](../tests/test_installed_tie.py)
requires the first difference at path index 2. It compares the valid
coordinates from the ordinary walk and the diagnostic, including the
terminal pair. The second input has a unique minimum and must keep its path.

We separately call `zimtohrli(preds, target)` on [first-31](cpu-witness.md),
a 31-sample target beginning with +0.75 and a silent prediction at 48 kHz.
We compare the public distance with the waveform diagnostic, enable
gradients on both inputs and require the same distance and finite gradients
for both. This checks connectivity through the installed public call.
It does not establish derivative accuracy. The waveform produces one frame,
so we cannot infer whether audio can reach the three-frame tie. These
controls contribute zero listening-study pairs.

For the ranked model we review the verifier’s
[independent statement](https://github.com/turian/verifyzimtohrli/blob/3f38b91e1f8e0ed5849ddc1de40624afee265ac3/Challenge.lean),
[allowed axioms](https://github.com/turian/verifyzimtohrli/blob/3f38b91e1f8e0ed5849ddc1de40624afee265ac3/comparator.json)
and [kernel replay](https://github.com/turian/verifyzimtohrli/blob/3f38b91e1f8e0ed5849ddc1de40624afee265ac3/scripts/check_statement.sh).
We require rejection of a provable restriction to equal axial costs.
The installed examples test a consequence of the ranking rule in PyTorch.

## Does NSIM reuse the frame chosen by the walk?

We also run the verifier’s [strict axial example](https://github.com/turian/verifyzimtohrli/blob/3c6c16b330c47e119e8e3c42e64cad65016af8a8/docs/alignment.md#does-nsim-use-a-repeated-frame)
in the source suite and both clean installations. Only reference frame 2,
band 0 contains a one. All other features are zero. At (1, 1) the costs
are 0.90394786214451761, 1 and 0. Advancing only the estimate gives
(1, 2), so we gather reference frame 1 again and get distance zero.

We keep the walk fixed and replace the reference indices on a copy passed
to NSIM with the step numbers. At step 2 this reads (2, 2) instead of
(1, 2). The extra one changes the means of bands 0 through 4 to the
binary32 value of 1/15. Structure stays one. If the measured intensity in
those five cells is $I$, the sum before averaging must be $379 + 5I$.
We require a positive distance after rounding the similarity to binary32,
then restore the lookup and check every captured NSIM tensor exactly.
This separate [regression test](../tests/test_installed_tie.py) leaves the
two rows in the `installed-tie-v1` exchange unchanged.

## Reproduce the check

We follow the [offline build and installation procedure](packaging.md)
and run `uv run --locked --offline --no-sync python -I tools/check_dist.py`
after the build. The [installation audit](installed.md) stages the
[observation script](../tools/installed_tie.py) and test outside the checkout.
We take the source test’s inputs from the [recorded wheel observations](https://github.com/turian/verifyzimtohrli/blob/b4f36d327fdd439e75fccfbd1a5e4853b60e168d/fixtures/installed-tie.jsonl)
at [the source commit](https://github.com/turian/torchzimtohrli/commit/28d4adfa007c2724af8b46ee39d71267cd45f1c0).
We check that altered observations fail, including a wrong path at zero
distance. Each clean installation must also execute the probe.
We run it in a fresh process with `python -I`. Isolation ignores
`PYTHONPATH` and omits the script and working directories from the default
import search. The conflicting module in the working directory checks
isolation. To exercise rejection of a reachable checkout, the separate
installation audit explicitly prepends its `src` directory to `sys.path`.
We check package ownership and the installed alignment module’s SHA-256.

On the CPython 3.13 wheel job we run the original installation, a separate
temporary installation with the one comparison changed, then the original
again in a fresh interpreter. We reuse the original installation for that
last run. The [independent replay](https://github.com/turian/verifyzimtohrli/blob/3f38b91e1f8e0ed5849ddc1de40624afee265ac3/docs/installed-tie.md)
calls for a separate reinstall from the original bytes. We check both wheel
digests and require the restored observations to match the original ones.
An installation or digest failure cannot demonstrate the wrong move.

Each `INSTALLED_TIE` log line contains JSON with the run label, base commit,
archive name and SHA-256, and an `observation` object. The base commit is the
checked-out source `HEAD` (the pull request head in PR jobs) for all three runs.
We change the comparison in a copy of the wheel without creating a commit.
The archive and module digests distinguish it from the original.
The observation records runtime versions, device, module location and digest, input hashes, paths,
costs and scores. We hash the feature and waveform values in order as
little-endian float32 bytes. The same job then runs the
[independent comparison](https://github.com/turian/verifyzimtohrli/issues/90) as a separate step.
It requires the pinned verifier inputs and their own expected decisions, which
this [installed regression](https://github.com/turian/torchzimtohrli/issues/88) does not read.
Before it compares, that step requires the checker's checkout to be at the pinned
revision and the manifest to match the digest in the installation log. It records
the Rust compiler, and rejects a report about another scope or module. Our
[tests](../tests/test_compare_tie.py) give it a checker that always passes and
require rejection.
