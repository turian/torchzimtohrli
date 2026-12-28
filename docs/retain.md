# Copy and restore the reviewed distribution

We start with one [audited build](packaging.md) and an independently
reviewed SHA-256 of its exact manifest. We record the source, lock, run
and attempt, manifest and both archive hashes with the
[candidate freeze](https://github.com/turian/torchzimtohrli/issues/25).
We keep the trusted pin separate from the files and the authorized
retrieval instructions private. CI keeps its copy for
[only seven days](release.md#prepare).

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
only after exit 0. Exit 1 means the input or the copy failed a check, such
as a digest mismatch or a link in place of a file. Exit 2 means the copy was
blocked, for example by a missing file, denied access, a symbolic link in
place of a directory, an existing destination or a bad command line. The message names only the error type.
On failure or interruption we inspect the inputs and use a fresh destination.

Before reporting success we call `fsync` on each copied file, on the new
directory and on its parent. Rereading a file only shows what the operating
system returns, which may still be cached. `fsync` asks it to write the data
to the device, and its guarantee depends on the filesystem and hardware.
We reject links in the source directory, the destination's parent and all of
their ancestors, and at the three file names. These checks are not atomic,
which is why we require exclusive control of both trees.

A qualification applies to the exact bytes. A change to the package bytes,
the scoring code or the required reference policy invalidates it. The command
provides no storage service or distribution permission.
