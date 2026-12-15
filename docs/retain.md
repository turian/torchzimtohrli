# Copy and restore the reviewed distribution

We use [the same offline copy](../tools/retain_dist.py) in both directions
for [candidate retention](https://github.com/turian/torchzimtohrli/issues/25).
On a private Linux worker with procfs, we start with the
[audited build](packaging.md) and a manifest SHA-256 from an independent
review. We use an existing, controlled parent outside the checkouts for
each new directory. We keep other writers out during each operation.

```sh
uv run --locked --offline --no-sync python -I -S -B tools/retain_dist.py \
  dist "$RETAINED" --expected-sha256 "$MANIFEST_SHA256"
uv run --locked --offline --no-sync python -I -S -B tools/retain_dist.py \
  "$RETAINED" "$RESTORED" --expected-sha256 "$MANIFEST_SHA256"
```

We check the pinned manifest, sdist, wheel and archived modules before and
after copying. We copy only those three files, leaving the checksum sidecar
behind. The command refuses links in the selected paths and any existing
destination. Exit 0 means the copies passed. On exit 2 we stop and inspect
the inputs. After an interruption we use a fresh destination.

We record the reviewed source, lock, run, selected pair of hashes and
private retrieval instructions with the freeze. We keep the manifest pin
independent of the copied files. The command makes no network request,
selects no storage service and grants no distribution rights. We still
need the [independent installed-wheel checks and release approval](release.md).
