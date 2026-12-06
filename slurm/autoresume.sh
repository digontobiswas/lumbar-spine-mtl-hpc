# Sourced by GPU job scripts: run a resumable command and, if the job is about to hit its time limit,
# stop it cleanly and submit the same job again (it continues from last.pt; finished stages are skipped).
#
# Needs in the job script:   #SBATCH --signal=B:USR1@900      (Slurm sends USR1 15 min before the limit)
# Usage:                     run_with_autoresume <job script path> <command...>
# Env:  MAX_RESUBMITS (default 6)  - safety cap on the number of follow-up jobs
#       RESUBMIT_COUNT             - set automatically on follow-up jobs
# Only a time-limit signal triggers a resubmission. A crash (non-zero exit) does NOT, so a bug cannot loop.

_AR_HIT=0
_ar_on_usr1() {
  _AR_HIT=1
  echo "[autoresume] $(date +%T) time limit approaching: stopping PID $_AR_PID"
  kill -TERM "$_AR_PID" 2>/dev/null || true
}

run_with_autoresume() {
  local script="$1"; shift
  local count="${RESUBMIT_COUNT:-0}" max="${MAX_RESUBMITS:-6}"
  echo "[autoresume] job ${SLURM_JOB_ID:-?} (resubmission ${count}/${max})"
  trap _ar_on_usr1 USR1
  "$@" &
  _AR_PID=$!
  local status=0
  # `wait` returns early when the trap fires; keep waiting until the child has really exited.
  while kill -0 "$_AR_PID" 2>/dev/null; do
    if wait "$_AR_PID"; then status=0; else status=$?; fi   # safe under set -e
  done
  trap - USR1
  if [[ "$_AR_HIT" == 1 ]]; then
    if (( count < max )); then
      cd "${SLURM_SUBMIT_DIR:?}"
      local new
      new=$(sbatch --parsable --job-name="${SLURM_JOB_NAME:-resume}" \
                   --export=ALL,RESUBMIT_COUNT=$((count + 1)) "$script") \
        && echo "[autoresume] submitted follow-up job $new" \
        || echo "[autoresume] ERROR: resubmission failed - resubmit manually: sbatch $script"
    else
      echo "[autoresume] MAX_RESUBMITS=$max reached - not resubmitting"
    fi
    return 0
  fi
  echo "[autoresume] command finished with exit code $status"
  return "$status"
}
