#!/usr/bin/env bash
set -e
adapter="$PWD/sim/uniad.py"
if [[ -n "${LATTE_UNIAD_PYTHON:-}" ]]; then
    py="$LATTE_UNIAD_PYTHON"
    if [[ "$py" != /* || ! -x "$py" || -d "$py" ]]; then
        echo 'Set LATTE_UNIAD_PYTHON to an absolute executable path in the policy environment.' >&2
        exit 2
    fi
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate uniad
    py="$(command -v python)"
fi
cd external/UniAD_SIM-main
export PYTHONPATH="$PWD"
export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="$1"
exec "$py" -B -u "$adapter" "$2"

