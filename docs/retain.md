# Copy and restore the reviewed distribution

We start with one [audited build](packaging.md) and an independently
reviewed SHA-256 of its exact manifest. We record the source, lock, run
and attempt, manifest and both archive hashes with the
[candidate freeze](https://github.com/turian/torchzimtohrli/issues/25).
We keep the trusted pin separate from the files and the authorized
retrieval instructions private. CI discards its rehearsal copies.

We use private POSIX staging with exclusive control of the directory
trees throughout each operation. We set `RETAINED` and `RESTORED` to
fresh paths under existing private parents outside both checkouts.
We use physical paths without symbolic links. We set `MANIFEST_SHA256`
from the review record. We retain the selected bytes before leaving the
build environment.

```sh
uv run --locked --offline --no-sync python -I -S -B tools/check_dist.py \
  --verify-manifest dist/manifest.json --expected-sha256 "$MANIFEST_SHA256" \
  --copy-to "$RETAINED"
```

In a clean environment with the same reviewed checker and the retained
directory available privately, we restore with the same pin.

```sh
uv run --locked --offline --no-sync python -I -S -B tools/check_dist.py \
  --verify-manifest "$RETAINED/manifest.json" --expected-sha256 "$MANIFEST_SHA256" \
  --copy-to "$RESTORED"
```

We check the manifest, both archives and their module hashes before and
after copying. We copy only these three files and ignore the checksum
sidecar. Copy mode rejects existing destinations and symbolic links.
We proceed to [qualification](release.md#qualify-the-exact-artifacts)
only after exit 0. On failure or interruption we inspect the inputs and
use a fresh destination. The command provides no storage service or
distribution permission.
