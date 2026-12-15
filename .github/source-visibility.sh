#!/bin/sh
# Desired GitHub visibility for this source repository only.
# Review all branches, history, issues, Actions logs and attachments before applying.
# This manual operation publishes no package, recording or release asset.
set -eu
repo=turian/torchzimtohrli
visibility=public

read_visibility() { gh api "repos/$repo" --jq .visibility; }
case "${1:-check}" in
    check) ;;
    apply)
        test "$#" = 2 || { echo "Supply the reviewed main commit after apply" >&2; exit 2; }
        test "$(git rev-parse HEAD)" = "$2"
        test "$(gh api "repos/$repo/commits/main" --jq .sha)" = "$2"
        test -z "$(git status --porcelain)"
        if [ "$(read_visibility)" = private ]; then
            gh repo edit "$repo" --visibility "$visibility" --accept-visibility-change-consequences
        fi
        ;;
    *) exit 2 ;;
esac
actual=$(read_visibility)
echo "$repo visibility is $actual"
test "$actual" = "$visibility"
