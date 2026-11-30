#!/usr/bin/env zsh
# 在独立进程内复用本机 CUDA12.1 与 welding_vla 现有 cuDNN/NCCL。

eval "$(micromamba shell hook --shell zsh)"
micromamba activate welding_vla || exit 1

# JAX0.5.3 不能使用 CUDA11.8 后端；CUDA12 库优先使用本机工具链，
# cuDNN/NCCL 则复用当前环境。动态库路径需要在 Python 启动前设置。
sla_nvidia_lib="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia"
sla_cuda_paths=(/usr/local/cuda-12.1/lib64)
for component in cudnn nccl cublas cusolver cusparse cufft cuda_runtime cuda_nvrtc; do
    if [[ -d "$sla_nvidia_lib/$component/lib" ]]; then
        sla_cuda_paths+=("$sla_nvidia_lib/$component/lib")
    fi
done
export LD_LIBRARY_PATH="${(j/:/)sla_cuda_paths}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="/usr/local/cuda-12.1/bin:$PATH"
# 告诉 XLA 到现有工具链中查找 ptxas 与 libdevice，不下载编译工具。
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_cuda_data_dir=/usr/local/cuda-12.1"
# 按需申请显存；持久化编译缓存供下一次训练和恢复复用。
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-/root/.cache/welding_path_vla/jax_compilation}"
# 不缓存 stdout，使重定向或后台运行时也能及时看到进度。
exec python -u "$@"
