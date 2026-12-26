#!/bin/sh
# Desired GitHub visibility for this source repository only.
# Review all branches, history, issues, Actions logs and attachments before applying.
# Run as `sh .github/source-visibility.sh check` or `... apply FULL_COMMIT_SHA`.
# This manual operation publishes no package, recording or release asset.
set -eu
repo=turian/torchzimtohrli
visibility=public

fail() { echo "FAIL $*" >&2; exit 1; }
read_visibility() { gh api "repos/$repo" --jq .visibility; }
# Read main as a stranger would: no token, and no user, system or checkout git settings.
read_anonymously() {
    env -i PATH="$PATH" HOME=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0 \
        git -C / ls-remote "https://github.com/$repo.git" refs/heads/main
}
case "${1:-check}" in
    check) ;;
    apply)
        test "$#" = 2 || { echo "Supply the reviewed main commit after apply" >&2; exit 2; }
        printf '%s\n' "$2" | grep -Eqx '[0-9a-f]{40}' || fail "give the full 40-character commit SHA"
        # Check the checkout that holds this script, even when invoked elsewhere.
        root=$(dirname -- "$0")/..
        test "$(git -C "$root" rev-parse HEAD)" = "$2" || fail "this checkout is not at $2"
        test "$(gh api "repos/$repo/commits/main" --jq .sha)" = "$2" || fail "main on GitHub is not at $2"
        status=$(git -C "$root" status --porcelain) || fail "could not read the checkout status"
        test -z "$status" || fail "this checkout has uncommitted files"
        if [ "$(read_visibility)" = private ]; then
            gh repo edit "$repo" --visibility "$visibility" --accept-visibility-change-consequences
        fi
        ;;
    *) exit 2 ;;
esac
actual=$(read_visibility)
echo "$repo visibility is $actual"
test "$actual" = "$visibility"
remote=$(read_anonymously) || fail "an anonymous reader cannot read $repo"
sha=${remote%%[!0-9a-f]*}
printf '%s\n' "$sha" | grep -Eqx '[0-9a-f]{40}' || fail "the anonymous read returned no main commit"
if [ "${1:-check}" = apply ]; then
    test "$sha" = "$2" || fail "the anonymous read of main is not at $2"
fi
echo "RECEIPT source-visibility repo=$repo visibility=$actual anonymous_main=$sha checked_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
