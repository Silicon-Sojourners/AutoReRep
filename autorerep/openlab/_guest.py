"""Python source passed to the isolated Linux interpreter over docker run -c."""

import io
import json
import os
import random
import sys
import traceback

import numpy as np


def run():
    header = json.loads(sys.stdin.buffer.readline())
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as bundle:
        data = dict(bundle)
    seed = header["seed"]
    random.seed(seed)
    np.random.seed(seed % (2**32))
    vram = int(os.environ.get("ARR_GPU_MB", "0"))
    project_state = os.environ.get("ARR_PROJECT_STATE") == "1"
    if os.environ.get("ARR_TORCH") == "1":
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if vram:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable in the selected runtime.")
            total = torch.cuda.get_device_properties(0).total_memory
            # nvidia-smi reports integer MiB, while CUDA gives the exact byte count.
            if vram > (total + 1024**2 - 1) // 1024**2:
                raise RuntimeError("Requested GPU memory exceeds hardware capacity.")
            torch.cuda.set_per_process_memory_fraction(min(1.0, vram * 1024**2 / total), 0)
            torch.cuda.reset_peak_memory_stats(0)
        torch.manual_seed(seed)
    env = {"__name__": "experiment_module", "np": np}
    exec(compile(header["code"], "experiment.py", "exec"), env)
    if not callable(env.get("experiment")):
        raise ValueError("Define experiment(data, seed).")
    output = env["experiment"](data, seed)
    if not isinstance(output, dict) or not 1 <= len(output) <= 64:
        raise ValueError("Return a dictionary of 1 to 64 numeric arrays.")
    if "gpu_peak_mb" in output:
        raise ValueError("gpu_peak_mb is reserved for the runtime.")
    if vram:
        torch.cuda.synchronize(0)
        peak = torch.cuda.max_memory_allocated(0)
        if peak <= 0:
            raise ValueError("GPU requested but no CUDA tensor was allocated. Move model and data to CUDA.")
        if peak > vram * 1024**2:
            raise ValueError("PyTorch allocator exceeded the requested GPU memory.")
        output["gpu_peak_mb"] = peak / 1024**2
    fields, chunks, n, regular = {}, [], 0, 0
    for name, item in output.items():
        if not isinstance(name, str) or not name.isidentifier() or len(name) > 80:
            raise ValueError("Array keys must be identifiers (up to 80 characters).")
        a = np.asarray(item)
        n += a.nbytes
        state = project_state and name == "state_bytes" and a.dtype == np.uint8 and a.ndim == 1
        if not state:
            regular += a.nbytes
        if regular > 32 * 1024**2:
            raise ValueError("Combined output exceeds 32 MiB.")
        if n > 256 * 1024**2:
            raise ValueError("Combined output including project state exceeds 256 MiB.")
        if (
            a.dtype.kind not in "buif"
            or a.itemsize > 8
            or (a.dtype.kind == "f" and not np.isfinite(a).all())
        ):
            raise ValueError(f"{name}: return only finite real numbers, integers or booleans.")
        fields[name] = [a.dtype.str, a.shape]
        chunks.append(memoryview(a) if state and a.flags.c_contiguous else a.tobytes())
    return {"fields": fields}, chunks


if __name__ == "__main__":
    # Reserve the one response stream. Prints, warnings and library logs stay inside.
    output_fd = os.fdopen(os.dup(1), "wb")
    with open(os.devnull, "wb") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)
    try:
        message, arrays = run()
    except BaseException as exc:
        lines = [f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename == "experiment.py"]
        line = exc.lineno if isinstance(exc, SyntaxError) else (lines[-1] if lines else 0)
        prefix = f"experiment.py:{line} " if line else ""
        message, arrays = {"error": prefix + type(exc).__name__ + ": " + str(exc)[:400]}, []
    with output_fd:
        output_fd.write(json.dumps(message).encode() + b"\n")
        output_fd.writelines(arrays)
