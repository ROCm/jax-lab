#!/usr/bin/env bash
# Install JAX ROCm wheels for benchmark runs.

set -euo pipefail

PYTHON="${PYTHON:-python3}"
JAXLIB_VERSION="${JAXLIB_VERSION:-head}"
WHEELS_DIR="${JAX_LAB_WHEELS_DIR:-${PWD}/dist}"
UTILITIES_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! "${ROCM_VERSION:-}" =~ ^(therock-)?([0-9]+)(\.[0-9]+)*$ ]]; then
  echo "error: ROCM_VERSION must be a version such as 10 or therock-10.1.0" >&2
  exit 2
fi
ROCM_MAJOR="${BASH_REMATCH[2]}"

# The caller already installed the wheels under test, e.g. a CI that built them.
if [[ "${JAXLIB_VERSION}" == "preinstalled" ]]; then
  "${PYTHON}" - "${ROCM_MAJOR}" <<'EOF' || exit 2
import importlib.metadata as m
import sys

names = {(d.metadata["Name"] or "").lower().replace("_", "-") for d in m.distributions()}
required = ("jax", "jaxlib", f"jax-rocm{sys.argv[1]}-plugin", f"jax-rocm{sys.argv[1]}-pjrt")
missing = [n for n in required if n not in names]
if missing:
    sys.exit(f"error: JAXLIB_VERSION=preinstalled, but {', '.join(missing)} not installed")
EOF
  return 0 2>/dev/null || exit 0
fi

"${PYTHON}" -m pip uninstall -y \
  jax \
  jaxlib \
  jax-rocm7-plugin \
  jax-rocm7-pjrt \
  jax-rocm10-plugin \
  jax-rocm10-pjrt || true

mkdir -p "${WHEELS_DIR}"
rm -f "${WHEELS_DIR}"/*.whl

case "${JAXLIB_VERSION}" in
  head)
    gcloud config set auth/disable_credentials True

    PYTAG="$("${PYTHON}" -c 'import sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}")')"
    PLATFORM="manylinux_2_27"   #TODO: make parametric
    ARCH="x86_64"               #TODO: make parametric

    gcloud storage cp gs://jax-nightly-artifacts/latest/jax*py3*none*any.whl "${WHEELS_DIR}/"
    gcloud storage cp \
      "gs://jax-nightly-artifacts/latest/jaxlib*${PYTAG}*${PLATFORM}*${ARCH}*.whl" \
      "${WHEELS_DIR}/"

    "${PYTHON}" -m pip install "${WHEELS_DIR}"/jaxlib-*.whl --no-deps
    "${PYTHON}" -m pip install "${WHEELS_DIR}"/jax-*.whl --no-deps
    # Keep this JAX selection while resolving plugin dependencies.
    "${PYTHON}" -m pip list --format=freeze | grep -E '^(jax|jaxlib)==' \
      > "${WHEELS_DIR}/jax-constraints.txt"

    ROCM_WHEELS_BASE_URL="https://d22q5eopkfeftw.cloudfront.net"
    # Version-tier LATEST pointer: rocm-wheels/<repo>/<branch>/<version>/LATEST.
    # The old flat rocm-wheels/LATEST is no longer updated (see PR #37444).
    ROCM_WHEELS_TIER="${ROCM_WHEELS_TIER:-${ROCM_WHEELS_REPO:-jax-ml/jax}/${ROCM_WHEELS_BRANCH:-main}/${ROCM_WHEELS_VERSION:-therock-latest}}"
    RESOLVED_S3_URI="$(curl -fsSL "${ROCM_WHEELS_BASE_URL}/rocm-wheels/${ROCM_WHEELS_TIER}/LATEST" | tr -d '[:space:]')"
    WHEELS_PATH="${RESOLVED_S3_URI#s3://jax-ci-amd/}"
    WHEELS_URL="${ROCM_WHEELS_BASE_URL}/${WHEELS_PATH%/}"

    echo "Downloading ROCm wheels from ${WHEELS_URL}..."

    LISTING="$(curl -fsSL "${WHEELS_URL}/")"
    FILES="$(echo "${LISTING}" | grep -oE 'href="[^"]+\.whl"' | cut -d'"' -f2)"

    PJRT="$(echo "${FILES}" | grep "jax_rocm${ROCM_MAJOR}_pjrt-" | head -n1)"
    PLUGIN="$(echo "${FILES}" | grep "jax_rocm${ROCM_MAJOR}_plugin-" | grep "${PYTAG}" | head -n1)"

    [[ -n "${PJRT}" && -n "${PLUGIN}" ]] || {
      echo "error: ROCm wheels not found" >&2
      exit 1
    }

    curl -fsSL -o "${WHEELS_DIR}/${PJRT}" "${WHEELS_URL}/${PJRT}"
    curl -fsSL -o "${WHEELS_DIR}/${PLUGIN}" "${WHEELS_URL}/${PLUGIN}"

    "${PYTHON}" -m pip install -c "${WHEELS_DIR}/jax-constraints.txt" \
      "${WHEELS_DIR}/${PJRT}" "${WHEELS_DIR}/${PLUGIN}"
    ;;

  latest_release)
    JAX_VERSION="${REFERENCE_JAX_VERSION:-$("${PYTHON}" "${UTILITIES_DIR}/latest_release_version.py")}"
    echo "Installing reference JAX ${JAX_VERSION} for ROCm ${ROCM_MAJOR}"
    "${PYTHON}" -m pip download --no-deps --only-binary=:all: \
      "jax==${JAX_VERSION}" "jaxlib==${JAX_VERSION}" \
      "jax-rocm${ROCM_MAJOR}-pjrt==${JAX_VERSION}.*" \
      "jax-rocm${ROCM_MAJOR}-plugin==${JAX_VERSION}.*" --dest "${WHEELS_DIR}/"
    "${PYTHON}" -m pip install "${WHEELS_DIR}"/*.whl
    ;;

  pypi_latest)
    "${PYTHON}" -m pip download \
      jax \
      jaxlib \
      "jax-rocm${ROCM_MAJOR}-pjrt" \
      "jax-rocm${ROCM_MAJOR}-plugin" \
      --dest "${WHEELS_DIR}/"

    "${PYTHON}" -m pip install "${WHEELS_DIR}"/*.whl
    ;;

  release)

    # Requires: S3_WHEELS_URI env var
    [[ -n "${S3_WHEELS_URI:-}" ]] || {
      echo "error: S3_WHEELS_URI required for release mode" >&2
      exit 2
    }

    PYTAG="$("${PYTHON}" -c 'import sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}")')"
    ROCM_WHEELS_BASE_URL="https://d22q5eopkfeftw.cloudfront.net"

    # Download ROCm plugin/pjrt from S3 via CloudFront
    WHEELS_PATH="${S3_WHEELS_URI#s3://jax-ci-amd/}"
    WHEELS_URL="${ROCM_WHEELS_BASE_URL}/${WHEELS_PATH%/}"
    echo "Downloading ROCm wheels from ${WHEELS_URL}..."

    LISTING="$(curl -fsSL "${WHEELS_URL}/")"
    FILES="$(echo "${LISTING}" | grep -oE 'href="[^"]+\.whl"' | cut -d'"' -f2)"
    PJRT="$(echo "${FILES}" | grep "jax_rocm${ROCM_MAJOR}_pjrt-" | head -n1)"
    PLUGIN="$(echo "${FILES}" | grep "jax_rocm${ROCM_MAJOR}_plugin-" | grep "${PYTAG}" | head -n1)"
    [[ -n "${PJRT}" && -n "${PLUGIN}" ]] || {
      echo "error: ROCm wheels not found at ${WHEELS_URL}" >&2
      exit 1
    }

    # Install jax/jaxlib from the selected source (PyPI/GCS - default is PyPI)
    JAX_WHEEL_SOURCE="${JAX_WHEEL_SOURCE:-pypi}"

    # Download JAX wheels from PyPI
    case "${JAX_WHEEL_SOURCE}" in
      pypi)
        # Derive JAX version from plugin wheel filename (strip .postN)
        JAX_VERSION="$(echo "${PLUGIN}" | grep -oP '\d+\.\d+\.\d+' | head -1)"
        echo "Installing jax/jaxlib==${JAX_VERSION} from PyPI"
        "${PYTHON}" -m pip download "jax==${JAX_VERSION}" "jaxlib==${JAX_VERSION}" \
          --no-deps --dest "${WHEELS_DIR}/"
        ;;

      gcs)
        [[ -n "${JAX_GCS_URI:-}" ]] || {
          echo "error: JAX_GCS_URI required for gcs source" >&2
          exit 2
        }

        # Use the same constants from HEAD mode above.
        PLATFORM="manylinux_2_27"
        ARCH="x86_64"
        GCS_BASE="${JAX_GCS_URI%/}"

        echo "Downloading jax/jaxlib wheels from ${GCS_BASE}"

        gcloud config set auth/disable_credentials True
        gcloud storage cp "${GCS_BASE}/jax*py3*none*any.whl" "${WHEELS_DIR}/"
        gcloud storage cp \
          "${GCS_BASE}/jaxlib*${PYTAG}*${PLATFORM}*${ARCH}*.whl" "${WHEELS_DIR}/"
        ;;

      *)
        echo "unknown JAX_WHEEL_SOURCE: ${JAX_WHEEL_SOURCE}" >&2
        exit 2
        ;;
    esac

    # Install downloaded wheels
    "${PYTHON}" -m pip install "${WHEELS_DIR}"/jaxlib-*.whl --no-deps
    "${PYTHON}" -m pip install "${WHEELS_DIR}"/jax-*.whl --no-deps
    # Keep this JAX selection while resolving plugin dependencies.
    "${PYTHON}" -m pip list --format=freeze | grep -E '^(jax|jaxlib)==' \
      > "${WHEELS_DIR}/jax-constraints.txt"

    # Install ROCm wheels
    curl -fsSL -o "${WHEELS_DIR}/${PJRT}" "${WHEELS_URL}/${PJRT}"
    curl -fsSL -o "${WHEELS_DIR}/${PLUGIN}" "${WHEELS_URL}/${PLUGIN}"
    "${PYTHON}" -m pip install -c "${WHEELS_DIR}/jax-constraints.txt" \
      "${WHEELS_DIR}/${PJRT}" "${WHEELS_DIR}/${PLUGIN}"
    ;;

  *)
    echo "unknown JAXLIB_VERSION: ${JAXLIB_VERSION}" >&2
    exit 2
    ;;
esac
