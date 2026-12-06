# Development image for vllm-rlt + the SenseNova-Loop-9B reference stack.
#
# Base: vLLM OpenAI nightly (Ubuntu 24.04, Python 3.14, PyTorch 2.14+cu130,
# transformers 5.24.1). The base vLLM environment is left untouched.
#
# The checkpoint's modeling_sensenova_loop.py calls
# transformers.models.qwen3_5.Qwen3_5ModelOutputWithPast, which was removed
# after transformers 5.18; SenseNova-Loop-9B is validated on 5.18.0. The image
# therefore installs a separate venv that inherits torch/triton/numpy from the
# base image, pins transformers==5.18.0, and installs this repository editable
# so source edits and rebuilds stay local to the checkout.
#
# Build:
#   docker build -t vllm-rlt:sensenova-loop-dev .
#
# Run (mount the checkpoint and the live source tree):
#   docker run --rm -it --gpus all --ipc=host --network host \
#     -v /data/weights/SenseNova-Loop-9B:/models/SenseNova-Loop-9B:ro \
#     -v /mnt/proj/vllm-rlt:/opt/vllm-rlt \
#     vllm-rlt:sensenova-loop-dev
#
# Reference smoke test inside the container (text-only, one GPU):
#   python - <<'PY'
#   import torch
#   from transformers import AutoModelForCausalLM, AutoTokenizer
#   model_id = "/models/SenseNova-Loop-9B"
#   tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
#   model = AutoModelForCausalLM.from_pretrained(
#       model_id, trust_remote_code=True, dtype=torch.bfloat16,
#       device_map={"": "cuda:0"}).eval()
#   ids = tok("13 * 7 =", return_tensors="pt").to("cuda:0")
#   out = model.generate(**ids, max_new_tokens=32, do_sample=False, use_cache=True)
#   print(tok.decode(out[0, ids.input_ids.shape[1]:], skip_special_tokens=True))
#   PY

FROM docker.1ms.run/vllm/vllm-openai:nightly

# torch's cpp_extension searches only $CUDA_HOME/include, while this image ships
# CUDA library headers inside pip packages. The base image already sets
# TORCH_CUDA_ARCH_LIST to a portable sm75-sm120 list, so the optional
# SiLU-and-Mul extension builds without a visible GPU and without per-host
# architecture selection. Mounting a host checkout over /opt/vllm-rlt hides the
# prebuilt module; vllm-rlt then uses its Torch fallback until it is reinstalled
# in the container.
ARG VLLM_RLT=/opt/vllm-rlt
ARG VENV=/opt/vllm-rlt-venv

ENV VIRTUAL_ENV=$VENV \
    PATH=$VENV/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_ENDPOINT=https://hf-mirror.com \
    UV_LINK_MODE=copy \
    CPATH=/usr/local/lib/python3.14/dist-packages/nvidia/cu13/include \
    LIBRARY_PATH=/usr/local/lib/python3.14/dist-packages/nvidia/cu13/lib

COPY . $VLLM_RLT
WORKDIR $VLLM_RLT

RUN set -eux; \
    nvidia_dir=$(python3 -c 'import pathlib, nvidia; print(list(nvidia.__path__)[0])'); \
    nvidia_include=$(printf '%s:' "$nvidia_dir"/cu*/include | sed 's/:$//'); \
    nvidia_lib=$(printf '%s:' "$nvidia_dir"/cu*/lib | sed 's/:$//'); \
    python3 -m venv --system-site-packages "$VENV"; \
    "$VENV/bin/python" -m pip install --no-cache-dir \
    "transformers==5.18.0" "flash-linear-attention==0.6.0"; \
    CPATH="$nvidia_include" LIBRARY_PATH="$nvidia_lib" \
    TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}" \
    "$VENV/bin/python" -m pip install --no-cache-dir --no-build-isolation -e ".[dev]"; \
    "$VENV/bin/python" -c "import transformers; from transformers.models.qwen3_5 import \
modeling_qwen3_5 as hf; assert transformers.__version__ == '5.18.0'; \
assert hasattr(hf, 'Qwen3_5ModelOutputWithPast')"; \
    "$VENV/bin/python" -c "import vllm_rlt, vllm_rlt._C; print('vllm_rlt', vllm_rlt.__file__)"; \
    rm -rf "$VLLM_RLT/build" /root/.cache/pip

# Same defaults as a shell-first dev container; explicit commands replace CMD.
ENTRYPOINT []
CMD ["bash", "-l"]
