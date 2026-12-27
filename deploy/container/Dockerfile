# The serving engine on vLLM's own image: vLLM 0.32.0 with Flatshare's scheduler at the serving profile's settings,
# which every start checks. deploy/container/README.md says how to build and run it. From the repository's root:
#
#     docker build -f deploy/container/Dockerfile -t flatshare-engine .
ARG VLLM_IMAGE=docker.io/vllm/vllm-openai:v0.32.0
FROM ${VLLM_IMAGE}

# The files that the engine needs, each at its path in the repository, where serving-check looks for the patches.
# .dockerignore lets in these and nothing else.
COPY . /opt/flatshare/
# Build the scheduler from the patches and the image's vLLM. Each start compares its hash with serving.json's.
RUN python3 /opt/flatshare/python/flatshare_vllm/src/flatshare_vllm/build.py make-room /opt/flatshare/make-room

ENV PYTHONPATH=/opt/flatshare/make-room \
    FLATSHARE_ENGINE_EFFECTIVE=/run/flatshare/engine-effective.json \
    VLLM_SERVER_DEV_MODE=0 \
    VLLM_HTTP_TIMEOUT_KEEP_ALIVE=60
# Every compile cache of the engine, and the CUDA driver's, in one directory for a volume. With the volume, only the
# first start compiles.
ENV VLLM_CACHE_ROOT=/opt/flatshare/cache/vllm \
    TORCHINDUCTOR_CACHE_DIR=/opt/flatshare/cache/inductor \
    TRITON_CACHE_DIR=/opt/flatshare/cache/triton \
    FLASHINFER_WORKSPACE_BASE=/opt/flatshare/cache/flashinfer \
    CUDA_CACHE_PATH=/opt/flatshare/cache/nv
ENTRYPOINT ["python3", "/opt/flatshare/deploy/container/serve.py"]
