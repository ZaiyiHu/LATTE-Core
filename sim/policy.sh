#!/usr/bin/env bash
set -e
adapter="$PWD/sim/uniad.py"
policy="${3:-uniad}"
case "$policy" in
    uniad) repo=UniAD_SIM-main; py="${LATTE_UNIAD_PYTHON:-}" ;;
    vad) repo=VAD_SIM-main; py="${LATTE_VAD_PYTHON:-${LATTE_UNIAD_PYTHON:-}}" ;;
    *) echo "Expected uniad or vad" >&2; exit 2 ;;
esac
if [[ -n "$py" ]]; then
    if [[ "$py" != /* || ! -x "$py" || -d "$py" ]]; then
        echo 'Set an absolute policy Python path.' >&2
        exit 2
    fi
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$policy"
    py="$(command -v python)"
fi
cd "external/$repo"
export PYTHONPATH="$PWD"
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="$1"
exec "$py" -B -u "$adapter" "$2" "$policy"

