# source this before running Phase B scripts
W=/sda1/url_storage/dongjae_ws/gs_window
export TMPDIR=$W/tmp TORCH_EXTENSIONS_DIR=$W/cache/torch_ext CUDA_HOME=$W/cache/cuda128
export PATH=$W/.venv/bin:$CUDA_HOME/bin:$PATH
export PIP_CACHE_DIR=$W/cache/pip UV_CACHE_DIR=$W/cache/uv
