#!/usr/bin/env bash
# Shared reference/candidate execution after a target prepares its command.

# Keep the candidate interpreter absolute when a reference venv changes PATH.
PYTHON="$("${PYTHON:-python3}" -c 'import sys; print(sys.executable)')"

_jax_packages() {
  "${PYTHON}" - <<'PY'
import importlib.metadata as metadata
import re

packages = {}
for dist in metadata.distributions():
    name = (dist.metadata["Name"] or "").lower().replace("_", "-")
    if name in ("jax", "jaxlib") or re.fullmatch(r"jax-rocm\d+-(plugin|pjrt)", name):
        packages[name] = dist.version
for name, version in sorted(packages.items()):
    print(f"{name}=={version}")
PY
}

_install_benchmark_environment() {
  local selection="$1" before after
  (cd "${JAX_LAB_DIR}" && PYTHON="${PYTHON}" JAXLIB_VERSION="${selection}" \
    bash utilities/install_jax_wheels.sh) || return $?
  before="$(_jax_packages)" || return $?
  printf '%s\n' "${before}" > "${JAX_CONSTRAINTS}" || return $?
  "${PYTHON}" -m pip install PyYAML || return $?
  install_benchmark_requirements || return $?
  after="$(_jax_packages)" || return $?
  if [[ "${before}" != "${after}" ]]; then
    echo "benchmark requirements changed the selected JAX packages" >&2
    diff -u "${JAX_CONSTRAINTS}" <(printf '%s\n' "${after}") >&2 || true
    return 2
  fi
}

_benchmark_once() {
  local log="$1" label="$2" output_dir="$3"
  shift 3
  local -a command=("$@")
  local i found=0
  command[0]="${PYTHON}"
  mkdir -p "${output_dir}" || return $?
  if [[ -n "${BASELINE_OUTPUT_FLAG:-}" ]]; then
    for i in "${!command[@]}"; do
      if [[ "${command[i]}" == "${BASELINE_OUTPUT_FLAG}="* ]]; then
        command[i]="${BASELINE_OUTPUT_FLAG}=${output_dir}"
        found=1
        break
      elif [[ "${command[i]}" == "${BASELINE_OUTPUT_FLAG}" && $((i + 1)) -lt ${#command[@]} ]]; then
        command[i+1]="${output_dir}"
        found=1
        break
      fi
    done
    if [[ "${found}" != 1 ]]; then
      echo "missing benchmark output flag: ${BASELINE_OUTPUT_FLAG}" >&2
      return 2
    fi
  fi
  benchmark_command_string "${command[@]}"
  MODEL_RUN_STARTED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  RUN_CODE=0
  run_with_log "${log}" "${label}" "${command[@]}" || RUN_CODE=$?
  if [[ "${RUN_CODE}" == 0 ]] && declare -F append_metric_from_log >/dev/null; then
    append_metric_from_log "${log}" || RUN_CODE=$?
  fi
  MODEL_RUN_COMPLETED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  # The caller records candidate failures in result.json; references must succeed.
  return 0
}

prepare_reference_baseline() {
  local log="$1" label="$2" spec="$3" workload="$4"
  shift 4
  BASELINE_TMP="$(mktemp -d)" || return $?
  trap 'rm -rf -- "${BASELINE_TMP}"' EXIT
  BASELINE_SPEC="${RUN_DIR}/benchspec.yml"
  cp "${spec}" "${BASELINE_SPEC}" || return $?
  if ! "${PYTHON}" -m venv "${BASELINE_TMP}/venv"; then
    echo "cannot create reference venv; is python3-venv installed?" >&2
    return 2
  fi
  (
    export VIRTUAL_ENV="${BASELINE_TMP}/venv"
    export PATH="${VIRTUAL_ENV}/bin:${PATH}"
    export PYTHON="${VIRTUAL_ENV}/bin/python"
    unset PYTHONHOME PYTHONPATH
    export JAX_LAB_WHEELS_DIR="${BASELINE_TMP}/reference-wheels"
    JAX_CONSTRAINTS="${BASELINE_TMP}/reference-constraints.txt"
    _install_benchmark_environment latest_release || exit $?
    local i reference_log reference_json
    local -a reference_results=()
    for i in 1 2 3; do
      reference_log="${RUN_DIR}/logs/reference-${i}.log"
      reference_json="${BASELINE_TMP}/reference-${i}.json"
      _benchmark_once "${reference_log}" "${label} reference ${i}" \
        "${BASELINE_TMP}/reference-${i}" "$@" || exit $?
      if [[ "${RUN_CODE}" != 0 ]]; then
        echo "reference ${i} failed; candidate will not run" >&2
        exit "${RUN_CODE}"
      fi
      "${PYTHON}" "${JAX_LAB_DIR}/utilities/benchcmp.py" \
        --benchspec "${BASELINE_SPEC}" --workload "${workload}" \
        --log "${reference_log}" --skip-comparison > "${reference_json}" || exit $?
      reference_results+=("${reference_json}")
      rm -rf -- "${BASELINE_TMP}/reference-${i}"
    done
    "${PYTHON}" "${JAX_LAB_DIR}/utilities/benchcmp.py" \
      --benchspec "${BASELINE_SPEC}" --workload "${workload}" \
      --calculate-baseline "${reference_results[@]}"
  )
}

run_candidate_benchmark() {
  local log="$1" label="$2"
  shift 2
  JAX_CONSTRAINTS="${BASELINE_TMP}/candidate-constraints.txt"
  _install_benchmark_environment "${JAXLIB_VERSION:-head}" || return $?
  _benchmark_once "${log}" "${label}" "${BASELINE_TMP}/candidate" "$@"
}
