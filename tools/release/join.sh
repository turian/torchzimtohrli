# Background chains. We start one with `chain NAME FUNCTION &` and join them all with `join NAME PID ...`.
chain() { set -euo pipefail; echo "CHAIN_START $1 $(ts)"; "$2"; echo "CHAIN_END $1 $(ts)"; }
# Wait for every chain. The first failure stops the run at once, also while another chain still works.
join() {
  local names=() pids=() i code left
  while [ $# -gt 0 ]; do names+=("$1"); pids+=("$2"); shift 2; done
  left=${#pids[@]}
  while [ "$left" -gt 0 ]; do
    for i in "${!pids[@]}"; do
      if [ -z "${pids[$i]}" ] || kill -0 "${pids[$i]}" 2>/dev/null; then continue; fi
      code=0; wait "${pids[$i]}" || code=$?
      cat "/tmp/chain.${names[$i]}.log"
      # A chain that ended early without an error code is a failure too.
      if [ "$code" != 0 ] || ! grep -q "^CHAIN_END ${names[$i]} " "/tmp/chain.${names[$i]}.log"; then
        echo "CHAIN_FAILED ${names[$i]} exit $code"; exit 1
      fi
      pids[$i]=; left=$((left - 1))
    done
    if [ "$left" -gt 0 ]; then sleep 1; fi
  done
}
