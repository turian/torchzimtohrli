#!/bin/bash
# test_join.sh: every way in which a background chain can fail must stop the run before the timed passes.
HERE=$(cd "$(dirname "$0")" && pwd)
one() { # WANT FIRST SECOND
  bash -c 'set -euo pipefail; ts() { date -u +%s; }; . "$1/join.sh"
    good() { sleep 1; echo fine; }; slow() { sleep 30; }
    fails() { false; echo not reached; }; quits() { exit 0; }; killed() { kill -9 $BASHPID 2>/dev/null || sh -c "kill -9 \$PPID"; sleep 1; }
    inner() { local a b; good & a=$!; (exit 3) & b=$!; wait "$a"; wait "$b"; }; piped() { false | cat; }
    chain a "$2" > /tmp/chain.a.log 2>&1 & A=$!; chain b "$3" > /tmp/chain.b.log 2>&1 & B=$!
    join a "$A" b "$B"; test -z "$(jobs -r)"; echo TIMED_PASSES' _ "$HERE" "$2" "$3" > /tmp/join.out 2>&1
  code=$?; got=stopped; if [ $code = 0 ] && grep -q TIMED_PASSES /tmp/join.out; then got=passed; elif grep -q TIMED_PASSES /tmp/join.out; then got=WRONG; fi
  [ $got = "$1" ] && echo "ok $1: $2 with $3 ($(grep CHAIN_FAILED /tmp/join.out))" || { echo "FAIL wanted $1, got $got: $2 with $3"; cat /tmp/join.out; bad=1; }
}
bad=0; start=$(date +%s); one passed good good
for f in fails quits killed inner piped; do one stopped $f slow; one stopped slow $f; done
echo "$(( $(date +%s) - start )) s"; rm -f /tmp/join.out /tmp/chain.[ab].log; exit $bad
