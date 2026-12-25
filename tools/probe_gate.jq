# The CI gate on one tools/probe_gradients.py report, given $probe and its exit status $code.
# Only signs-96 has to pass. The longer probes may stay unresolved, but BLOCKED also covers a
# gradient that changed on replay, and an unresolved sweep still records a disagreement with the
# finite differences. We accept neither.
select(.case == $probe and .device == "cpu") |
{case, verdict, reason, direction_sha256, directional_verdict,
 gates: [.directional_reasons[]?.gate],
 finest: (.steps[-1] | {projection, slope, budget}), decrease: .descent.decrease}
| if ($code == 0 and .verdict == "PASS") or
     ($code == 2 and .verdict == "BLOCKED" and $probe != "signs-96" and
      .reason == "UNRESOLVED" and (.gates | index("projection") | not))
  then . else error(tostring) end
