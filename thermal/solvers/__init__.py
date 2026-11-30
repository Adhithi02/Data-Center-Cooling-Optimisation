"""Backend registry. GPU backends are imported lazily so the CPU code runs
on machines without CUDA."""

BACKENDS = ["numpy", "serial", "cpu-parallel", "gpu", "gpu-shared", "gpu-adaptive"]


def make_solver(name, fields, T0, **kw):
    if name == "numpy":
        from .cpu import NumpySolver as S
    elif name == "serial":
        from .cpu import SerialSolver as S
    elif name == "cpu-parallel":
        from .cpu import ParallelCPUSolver as S
    elif name == "gpu":
        from .gpu import GPUSolver as S
    elif name == "gpu-shared":
        from .gpu import GPUSharedSolver as S
    elif name == "gpu-adaptive":
        from .adaptive import AdaptiveGPUSolver as S
    else:
        raise ValueError(f"unknown backend {name!r}; choose from {BACKENDS}")
    return S(fields, T0, **kw)


def gpu_available():
    try:
        from numba import cuda
        return cuda.is_available()
    except Exception:
        return False
