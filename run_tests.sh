#!/bin/sh
# Run every test group at the same time. Fails when any group fails.
cd "$(dirname "$0")" || exit 1
PY="${PY:-$(uv python find --no-python-downloads 3.12)}"
export PYTHONPATH=src:tests
pids=""
export OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
for group in test_harness.Labels test_harness.Sandbox test_harness.BrokenSetup test_harness.Judging \
             test_decide.Choosing test_meter.Maths test_meter.Rules test_meter.Signal test_meter.Trap test_meter.CheapOnly test_meter.Difficulty test_meter.ClearCases \
             test_learning.Lora test_learning.Gate test_learning.Night test_exam.Versions test_exam.Opening \
             test_cross_check.Checking test_cross_check.LookAlikes test_cross_check.Values test_cross_check.Exam test_cross_check.Exercises; do
  "$PY" -W ignore -m unittest "$group" & pids="$pids $!"
done
status=0
for pid in $pids; do wait "$pid" || status=1; done
[ "$status" = 0 ] && echo "ALL GROUPS PASSED" || echo "SOME GROUPS FAILED"
exit "$status"
