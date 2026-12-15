# Can an installed wheel take the wrong path and still score zero?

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
We compare the public distance with the waveform diagnostic. This call
produces one frame. It cannot establish reachability of the three-frame
tie from audio. These controls contribute zero listening-study pairs.

## Reproduce the check

We follow the [offline build and installation procedure](packaging.md)
and run `uv run --locked --offline --no-sync python -I tools/check_dist.py`
after the build. The [installation audit](installed.md) stages the
[observation script](../tools/installed_tie.py) and test outside the checkout.
The source suite skips this test. Each clean installation must execute it.
We use a fresh isolated Python process in a temporary directory containing
a conflicting module name. We check package ownership and the installed
alignment module’s SHA-256 before accepting the observations.

On the CPython 3.13 wheel job we run the original installation, a separate
temporary installation with the one comparison changed, then the original
again. We check both wheel digests. An installation or digest failure fails
the run before it can count as evidence of the wrong move. We require the
restored observations to match the original ones.

Each `INSTALLED_TIE` log line contains JSON with the run label, base commit,
archive name and SHA-256, and an `observation` object. The object records the
runtime versions, device, module location and digest, input hashes, paths,
costs and scores. We hash the feature and waveform values in order as
little-endian float32 bytes. We keep the [independent comparison](https://github.com/turian/verifyzimtohrli/issues/90)
separate from this [installed regression](https://github.com/turian/torchzimtohrli/issues/88).
It requires the pinned verifier inputs and their own expected decisions.
