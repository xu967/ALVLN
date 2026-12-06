#!/usr/bin/env bash
# uav_rgb 环境变量：幂等加载，自动剥离宿主机 AppImage 注入的污染变量。
unset PYTHONHOME
if [[ -n "${PYTHONPATH:-}" ]]; then
  PYTHONPATH="$(echo "$PYTHONPATH" | tr ':' '\n' | grep -v 'cockpit-tools/app/squashfs-root' | paste -sd: -)"
  export PYTHONPATH
fi
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  LD_LIBRARY_PATH="$(echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -v 'cockpit-tools/app/squashfs-root' | paste -sd: -)"
  export LD_LIBRARY_PATH
fi

export UAV_RGB_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export CUDA_HOME="/usr/local/cuda-12.8"
export CUDA_PATH="$CUDA_HOME"
export DATA_ROOT="${DATA_ROOT:-/root/rivermind-data}"
export UAV_RGB_PYTHON="${UAV_RGB_PYTHON:-$UAV_RGB_ROOT/.venv-tools/bin/python}"

__uav_rgb_prepend() {
  local var_name="$1" dir="$2"
  case ":${!var_name-}:" in
    *":$dir:"*) ;;
    *) export "${var_name}=$dir${!var_name:+:${!var_name}}" ;;
  esac
}
__uav_rgb_prepend PATH "$CUDA_HOME/bin"
__uav_rgb_prepend LD_LIBRARY_PATH "$CUDA_HOME/lib64"
unset -f __uav_rgb_prepend

export CUDNN_HOME=""
