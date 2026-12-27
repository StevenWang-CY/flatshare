"""Check the selected vLLM backend on logical device zero before loading a checkpoint."""

import argparse
import os
import sys
from importlib.metadata import version

BACKENDS = ("cuda", "rocm", "xpu", "mlx")


def check_platform(platform, expected: str) -> None:
    # PyTorch calls HIP devices "cuda", and Metal advertises a CPU device to
    # PyTorch. vLLM's platform identifies the runtime in both cases.
    if platform.is_out_of_tree() and type(platform).__module__.startswith("vllm_metal."):
        actual = "mlx"
    else:
        actual = platform.device_name
    if actual != expected:
        raise ValueError(f"requested {expected}, vLLM selected {type(platform).__name__}")


def check_mlx() -> tuple[str, int, float]:
    from vllm_metal import envs

    if envs.VLLM_METAL_BACKEND != "mlx" or envs.VLLM_MLX_DEVICE != "gpu":
        raise ValueError("MLX serving requires VLLM_METAL_BACKEND=mlx and VLLM_MLX_DEVICE=gpu")
    import mlx.core as mx

    if not mx.metal.is_available():
        raise ValueError("Metal is unavailable to MLX")
    device = mx.device_info()
    with mx.stream(mx.gpu):
        matrix = mx.ones((16, 16))
        result = (matrix @ matrix)[0, 0].item()
    return device["device_name"], device["memory_size"], result


def check_torch(backend: str) -> tuple[str, int, float]:
    import torch

    device = "xpu" if backend == "xpu" else "cuda"
    runtime = getattr(torch, device)
    if not runtime.is_available():
        raise ValueError(f"no visible {backend} GPU in PyTorch {torch.__version__}")
    if backend != "xpu" and bool(torch.version.hip) != (backend == "rocm"):
        raise ValueError(f"PyTorch {torch.__version__} does not match {backend}")
    props = runtime.get_device_properties(0)
    matrix = torch.ones((16, 16), device=f"{device}:0")
    return props.name, props.total_memory, (matrix @ matrix)[0, 0].item()


def check(backend: str) -> None:
    from vllm.platforms import current_platform

    check_platform(current_platform, backend)
    name, memory, result = check_mlx() if backend == "mlx" else check_torch(backend)
    if result != 16:
        raise ValueError(f"{backend} matrix product returned {result}, expected 16")
    print(
        f"vLLM {version('vllm')} on {backend}:0, {name}, {memory / 2**30:.1f} GiB total",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=BACKENDS)
    parser.add_argument("command", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        check(args.backend)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    if args.command:
        # Drop the probe's GPU context before vLLM profiles memory or forks.
        os.execv(sys.executable, [sys.executable, *args.command])
