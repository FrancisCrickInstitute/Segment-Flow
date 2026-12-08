#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# prebuild_all.sh — Pre-build all Segment-Flow conda environments
# ---------------------------------------------------------------------------
# Discovers available models by scanning run_*.py scripts (mirrors main.nf
# logic) and calls prebuild.nf once per model so that Nextflow populates the
# shared conda cacheDir.  The two fixed environments (combine_stacks,
# setup_model) are built on the first iteration and are cache-hits thereafter.
#
# Usage:
#   ./prebuild_all.sh [PROFILE] [--bioformats]
#
# Arguments:
#   PROFILE        Nextflow profile to use (default: crick)
#   --bioformats   Also fetch the Bio-Formats jars into the profile's
#                  JGO_CACHE_DIR / M2_REPO (needed once per aiod_utils pin)
#
# Example:
#   ./prebuild_all.sh crick --bioformats
# ---------------------------------------------------------------------------
set -euo pipefail

PROFILE="crick"
BIOFORMATS=false
for arg in "$@"; do
    case "$arg" in
        --bioformats) BIOFORMATS=true ;;
        -*) echo "ERROR: Unknown option: $arg" >&2; exit 1 ;;
        *) PROFILE="$arg" ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="${SCRIPT_DIR}/modules/models/resources/usr/bin"

# Discover available models — same logic as main.nf
models=()
while IFS= read -r model; do
    models+=("$model")
done < <(
    for f in "${BIN_DIR}"/run_*.py; do
        basename "$f" .py | sed 's/^run_//'
    done | sort
)

if [[ ${#models[@]} -eq 0 ]]; then
    echo "ERROR: No run_*.py scripts found in ${BIN_DIR}" >&2
    exit 1
fi

echo "=============================================="
echo "  Segment-Flow conda environment prebuild"
echo "=============================================="
echo "Profile    : ${PROFILE}"
echo "Models     : ${models[*]}"
echo "Bio-Formats: ${BIOFORMATS}"
echo ""

for model in "${models[@]}"; do
    echo "--- Building envs for model: ${model} ---"
    extra_args=()
    # The jars are shared by every env, so fetch them on the first run only
    if [[ "$BIOFORMATS" == true ]]; then
        extra_args+=(--prebuild_bioformats)
        BIOFORMATS=done
    fi
    nextflow run "${SCRIPT_DIR}/prebuild.nf" \
        -profile "${PROFILE}" \
        --model  "${model}" \
        ${extra_args[@]+"${extra_args[@]}"}
    echo ""
done

echo "=============================================="
echo "  All conda environments built successfully."
echo "=============================================="
