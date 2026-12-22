#!/usr/bin/env bash
# Run from the repository root after creating the venv(s). See docs/RUN.md.
set -euo pipefail
export PYTHONNOUSERSITE=1
unset PYTHONPATH
export MAX_JOBS="${MAX_JOBS:-4}"
index=https://download.pytorch.org/whl/cu118
source_dir="${LATTE_CUDA_SOURCES:-$PWD/.cuda-sources}"
fetch() {
    local path="$source_dir/$1" project="$2" rev="$3"
    if [[ -n "${LATTE_CUDA_SOURCES:-}" ]]; then
        [[ -d "$path" ]] || { echo "Missing $path" >&2; exit 1; }
        return
    fi
    if [[ ! -e "$path" ]]; then
        git clone --filter=blob:none --no-checkout "https://github.com/$project.git" "$path"
        git -C "$path" checkout --detach "$rev"
    fi
    [[ "$(git -C "$path" rev-parse HEAD)" == "$rev" ]] || {
        echo "Unexpected revision in $path. Use a fresh source directory." >&2
        exit 1
    }
    git -C "$path" submodule update --init --recursive
}
case "${1:-}" in
    sim)
        py="$PWD/.venv-sim/bin/python"
        "$py" -m pip install pip==25.2
        "$py" -m pip install torch==2.4.1+cu118 --index-url "$index"
        "$py" -m pip install ninja wheel==0.45.1 packaging==24.2 setuptools==78.1.0 -r requirements-gpu.txt
        fetch splat hyzhou404/HUGSIM_splat 88f2a40c4e2f6bafde2beeaba6c43bbb0ccb1f5f
        fetch tiny NVlabs/tiny-cuda-nn 2e757bbe781db59c4980d389d7dccbf5edc09669
        export CUDA_VISIBLE_DEVICES="${SIM_GPU:?Set SIM_GPU}"
        "$py" -m pip install --no-build-isolation "$source_dir/splat"
        "$py" -m pip install --no-build-isolation "$source_dir/tiny/bindings/torch"
        ;;
    policy)
        py="$PWD/.venv-policy/bin/python"
        "$py" -m pip install pip==25.2
        "$py" -m pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 --index-url "$index"
        "$py" -m pip install wheel==0.45.1 ninja packaging==24.2 numpy==1.22.4 \
            setuptools==60.2.0 opencv-python==4.11.0.86 yapf==0.40.1
        fetch mmcv open-mmlab/mmcv f4167fe1e3d106cd641708d269ddbff568393437
        export CUDA_VISIBLE_DEVICES="${POLICY_GPU:?Set POLICY_GPU}"
        MMCV_WITH_OPS=1 FORCE_CUDA=1 "$py" -m pip install --no-build-isolation "$source_dir/mmcv"
        "$py" -m pip install --no-build-isolation -r requirements-policy.txt
        ;;
    *) echo "Usage: bash scripts/setup_linux.sh sim|policy" >&2; exit 2 ;;
esac
"$py" -m pip check
