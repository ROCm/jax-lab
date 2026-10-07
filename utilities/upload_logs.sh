#!/usr/bin/env bash
# Upload result.json and logs for one benchmark job to the jax-lab S3 prefix:
#   s3://<bucket>/benchmarks/<org>/<repo>/<ref>/<nightly|manual>/<run_key>/<combo>/
# run_key is DATE_run_id_attempt, the same key the results database uses.
# Required: TARGET, WORKLOAD, COMBO, BENCH_KIND, GITHUB_REPOSITORY, GITHUB_REF_NAME,
# GITHUB_RUN_ID, GITHUB_RUN_ATTEMPT. Optional: JAX_LAB_S3_BUCKET.
set -euo pipefail

: "${TARGET:?}" "${WORKLOAD:?}" "${COMBO:?}" "${BENCH_KIND:?}"
: "${GITHUB_REPOSITORY:?}" "${GITHUB_REF_NAME:?}" "${GITHUB_RUN_ID:?}" "${GITHUB_RUN_ATTEMPT:?}"

case "${BENCH_KIND}" in
  nightly|manual) ;;
  *) echo "::error::BENCH_KIND must be nightly or manual, got ${BENCH_KIND}" >&2; exit 2 ;;
esac

# Annotate failures so a green job with a failed upload is visible in the run summary.
trap 'status=$?; if (( status != 0 )); then echo "::error::S3 upload failed for ${COMBO} (exit ${status})"; fi' EXIT

BUCKET="${JAX_LAB_S3_BUCKET:-jax-lab-amd}"
artifact_dir="targets/${TARGET}/run_artifacts/${WORKLOAD}"
if [[ ! -d "${artifact_dir}" ]]; then
  echo "::error::no artifact directory ${artifact_dir}" >&2
  exit 1
fi

# Prefer the key recorded by the benchmark; fall back when it died before writing result.json.
run_key=""
if [[ -f "${artifact_dir}/result.json" ]]; then
  run_key="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["run_key"])' \
    "${artifact_dir}/result.json")"
fi
run_key="${run_key:-$(date -u +%F)_${GITHUB_RUN_ID}_${GITHUB_RUN_ATTEMPT}}"

ref="${GITHUB_REF_NAME//\//_}"
dest="s3://${BUCKET}/benchmarks/${GITHUB_REPOSITORY}/${ref}/${BENCH_KIND}/${run_key}/${COMBO}/"
echo "Uploading ${artifact_dir} to ${dest}"

aws s3 cp "${artifact_dir}/" "${dest}" --recursive \
  --exclude '*' --include 'result.json' --include 'logs/*.log' --only-show-errors
