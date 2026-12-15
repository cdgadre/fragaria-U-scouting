# -*- coding: utf-8 -*-
"""
gpu_device.py
=============
One shared choice of compute device for every pipeline step.

Order: CUDA (NVIDIA)  ->  MPS (Apple GPU)  ->  CPU.

Override with the environment variable PIPELINE_DEVICE (cuda, cuda:0, mps, cpu),
or with `run_pipeline_farm1.py --device ...`, which sets it for every step.
Step 1 OCR alone can be overridden with STEP1_OCR_DEVICE (e.g. if EasyOCR
misbehaves on a particular GPU).

Import this module BEFORE torch / ultralytics / easyocr, so that
PYTORCH_ENABLE_MPS_FALLBACK=1 is set in time: any operation the Apple GPU does
not support then runs on the CPU instead of crashing the step.
"""
from __future__ import annotations

import gc
import os
import platform
import sys

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch  # noqa: E402  (must come after the env var above)

_VALID = ("cpu", "mps", "cuda")


def _cuda_ok() -> bool:
    try:
        return torch.cuda.is_available()
    except Exception:
        return False


def _mps_ok() -> bool:
    try:
        return bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()
    except Exception:
        return False


def _gpu_hint() -> str | None:
    """Why there is probably a GPU we are NOT using (for the loud warning)."""
    sysname = platform.system()
    if sysname == "Darwin" and platform.machine() == "arm64":
        if not getattr(torch.backends, "mps", None) or not torch.backends.mps.is_built():
            return ("this is an Apple Silicon Mac but this PyTorch build has no MPS support. "
                    "Reinstall:  pip install -U torch torchvision")
        return ("this is an Apple Silicon Mac but MPS is not available "
                "(needs macOS 12.3+ and a native arm64 Python, not one running under Rosetta).")
    if sysname in ("Windows", "Linux"):
        cuda_build = getattr(torch.version, "cuda", None)
        has_nvidia = False
        try:
            import shutil
            has_nvidia = shutil.which("nvidia-smi") is not None
        except Exception:
            pass
        if has_nvidia and not cuda_build:
            return ("an NVIDIA GPU is present but the CPU-only PyTorch is installed "
                    f"(torch {torch.__version__}). Reinstall the CUDA build, see CHANGES.md:\n"
                    "      pip uninstall -y torch torchvision\n"
                    "      pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124")
        if has_nvidia and cuda_build:
            return ("an NVIDIA GPU is present and PyTorch has CUDA "
                    f"{cuda_build}, but CUDA is not available. Update the NVIDIA driver.")
    return None


def _auto() -> str:
    if _cuda_ok():
        return "cuda"
    if _mps_ok():
        return "mps"
    return "cpu"


def _resolve(requested: str | None) -> str:
    if not requested or requested.strip().lower() in ("", "auto"):
        return _auto()
    req = requested.strip().lower()
    base = req.split(":")[0]
    if base not in _VALID:
        print(f"[device] WARNING: unknown device '{requested}', picking automatically.")
        return _auto()
    if base == "cuda" and not _cuda_ok():
        print(f"[device] WARNING: '{requested}' requested but CUDA is not available.")
        return _auto()
    if base == "mps" and not _mps_ok():
        print(f"[device] WARNING: '{requested}' requested but MPS is not available.")
        return _auto()
    return req


def _describe(dev: str) -> str:
    if dev.startswith("cuda"):
        idx = int(dev.split(":")[1]) if ":" in dev else 0
        p = torch.cuda.get_device_properties(idx)
        return f"{p.name}, {p.total_memory / 1024 ** 3:.1f} GB"
    if dev == "mps":
        return f"Apple GPU ({platform.machine()}, macOS {platform.mac_ver()[0]})"
    return f"{os.cpu_count()} CPU cores"


DEVICE: str = _resolve(os.environ.get("PIPELINE_DEVICE"))


def report(step: str) -> str:
    """Print the chosen device at the start of a step, warn loudly on CPU fallback."""
    print(f"[{step}] device: {DEVICE}  ({_describe(DEVICE)})  torch {torch.__version__}", flush=True)
    if DEVICE == "cpu" and os.environ.get("PIPELINE_DEVICE", "").lower() != "cpu":
        hint = _gpu_hint()
        if hint:
            bar = "!" * 78
            print(f"\n{bar}\n[{step}] WARNING: running on the CPU, this will be MUCH slower.\n"
                  f"  Reason: {hint}\n{bar}\n", file=sys.stderr, flush=True)
    return DEVICE


def easyocr_reader(langs, step: str = "Step1"):
    """EasyOCR reader on the chosen device.

    EasyOCR >= 1.7.1 accepts the device name directly (and uses MPS).  Older
    versions only know CUDA and silently fall back to CPU, so for those the
    models are moved to the GPU here by hand."""
    import easyocr

    want = _resolve(os.environ.get("STEP1_OCR_DEVICE") or DEVICE)
    gpu_arg = False if want == "cpu" else want
    print(f"Loading EasyOCR reader  (easyocr {getattr(easyocr, '__version__', '?')}, "
          f"requested device={want}) ...", flush=True)
    reader = easyocr.Reader(list(langs), gpu=gpu_arg)
    _ocr_langs[id(reader)] = list(langs)

    got = str(getattr(reader, "device", "cpu"))
    if want != "cpu" and got != want:
        try:
            reader.detector.to(want)
            reader.recognizer.to(want)
            reader.device = want
            got = want
            print(f"  (older EasyOCR: moved its models to {want} by hand; "
                  f"'pip install -U easyocr' to avoid this)")
        except Exception as e:  # keep running on CPU rather than failing
            print(f"  could not move EasyOCR to {want} ({e}); staying on {got}")
    print(f"  EasyOCR device: {got}", flush=True)
    if got == "cpu" and want != "cpu":
        print(f"[{step}] WARNING: EasyOCR is on the CPU although {want} was requested.",
              file=sys.stderr, flush=True)
    return reader


# ---------------------------------------------------------------------------
# GPU out-of-memory fallback
# ---------------------------------------------------------------------------
# On Apple Silicon the GPU shares RAM with everything else and PyTorch caps it
# (about 9 GB on a 16 GB M1).  A frame with many detections can make one
# step (e.g. building full-resolution segmentation masks) ask for ~2 GB at
# once and fail with "MPS backend out of memory".  Instead of crashing the
# whole step, `predict()` / `ocr_readtext()` below free the GPU cache and rerun
# just that one call on the CPU (same model file, same settings), then go back
# to the GPU for the next call.  A CPU copy of the model is loaded the first
# time it is needed and kept for later fallbacks.
#
# The GPU cache is also emptied every EMPTY_CACHE_EVERY calls (environment
# variable PIPELINE_EMPTY_CACHE_EVERY, default 10, 0 = never) so memory left
# over from earlier frames does not pile up.

EMPTY_CACHE_EVERY: int = int(os.environ.get("PIPELINE_EMPTY_CACHE_EVERY", "10") or 0)

_calls = 0
_cpu_models: dict = {}   # id(GPU model) -> CPU copy of the same YOLO model
_ocr_langs: dict = {}    # id(EasyOCR reader) -> its language list
_cpu_readers: dict = {}  # id(GPU reader) -> CPU EasyOCR reader
fallback_count = 0       # how many calls were rerun on the CPU (printed in the log)


def is_gpu_oom(err: BaseException) -> bool:
    """True for 'MPS backend out of memory' and 'CUDA out of memory' errors."""
    msg = str(err).lower()
    return "out of memory" in msg and ("mps" in msg or "cuda" in msg)


def free_gpu_memory() -> None:
    """Release cached GPU memory that PyTorch is holding but no longer using."""
    gc.collect()
    try:
        if _mps_ok() and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
        if _cuda_ok():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _tick() -> None:
    global _calls
    _calls += 1
    if EMPTY_CACHE_EVERY > 0 and _calls % EMPTY_CACHE_EVERY == 0:
        free_gpu_memory()


def _note_fallback(what: str) -> None:
    global fallback_count
    fallback_count += 1
    print(f"[device] WARNING: GPU ran out of memory on {what}; "
          f"rerunning this one on the CPU (fallback #{fallback_count}). "
          f"Next calls go back to {DEVICE}.", file=sys.stderr, flush=True)


def _cpu_model(model):
    key = id(model)
    if key not in _cpu_models:
        from ultralytics import YOLO
        weights = getattr(model, "ckpt_path", None) or getattr(model, "model_name", None)
        if not weights:
            raise RuntimeError("cannot find the weights file of this model for the CPU fallback")
        print(f"[device] loading a CPU copy of {os.path.basename(str(weights))} for the fallback",
              file=sys.stderr, flush=True)
        _cpu_models[key] = YOLO(weights, task=getattr(model, "task", None))
    return _cpu_models[key]


def predict(model, source, **kwargs):
    """`model.predict(source, **kwargs)` with a CPU retry on GPU out-of-memory.

    Takes exactly the same arguments as YOLO's predict (including device=...)
    and returns the same results, so it is a drop-in replacement."""
    device = str(kwargs.get("device", DEVICE) or DEVICE).lower()
    if device == "cpu":
        return model.predict(source, **kwargs)
    oom = False
    try:
        result = model.predict(source, **kwargs)
    except RuntimeError as e:
        if not is_gpu_oom(e):
            raise
        oom = True  # handled below, after the except block lets go of the GPU tensors
    if not oom:
        _tick()
        return result
    free_gpu_memory()
    _note_fallback(f"a {getattr(model, 'task', 'model')} prediction")
    cpu_kwargs = dict(kwargs, device="cpu")
    result = _cpu_model(model).predict(source, **cpu_kwargs)
    free_gpu_memory()
    return result


def ocr_readtext(reader, image, **kwargs):
    """`reader.readtext(image, **kwargs)` with a CPU retry on GPU out-of-memory."""
    if str(getattr(reader, "device", "cpu")).lower() == "cpu":
        return reader.readtext(image, **kwargs)
    oom = False
    try:
        result = reader.readtext(image, **kwargs)
    except RuntimeError as e:
        if not is_gpu_oom(e):
            raise
        oom = True
    if not oom:
        _tick()
        return result
    free_gpu_memory()
    _note_fallback("an OCR read")
    key = id(reader)
    if key not in _cpu_readers:
        import easyocr
        langs = _ocr_langs.get(key) or list(getattr(reader, "lang_list", None) or ["en"])
        print("[device] loading a CPU EasyOCR reader for the fallback", file=sys.stderr, flush=True)
        _cpu_readers[key] = easyocr.Reader(langs, gpu=False)
    result = _cpu_readers[key].readtext(image, **kwargs)
    free_gpu_memory()
    return result
