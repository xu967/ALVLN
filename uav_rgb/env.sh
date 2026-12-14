#!/usr/bin/env bash
# uav_rgb 环境变量：幂等加载，自动剥离宿主机 AppImage 注入的污染变量。
unset PYTHONHOME
# 宿主自带的 libnghttp2 和系统 libcurl 不兼容。全是宿主路径时也要兼容 pipefail。
__uav_rgb_filter_host() {
  local name="$1" dir result=""
  local -a dirs
  [[ -n "${!name-}" ]] || return 0
  IFS=: read -r -a dirs <<< "${!name}"
  for dir in "${dirs[@]}"; do
    [[ -z "$dir" || "$dir/" == */cockpit-tools/app/squashfs-root/* ]] && continue
    [[ "$dir" =~ ^/tmp/appimage_extracted_[[:xdigit:]]{32}(/|$) ]] && continue
    result+="${result:+:}$dir"
  done
  export "$name=$result"
}
__uav_rgb_filter_host PYTHONPATH
__uav_rgb_filter_host LD_LIBRARY_PATH
unset -f __uav_rgb_filter_host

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
