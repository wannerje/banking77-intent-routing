"""Efficiency measurements: time, peak memory, inference latency and throughput, model size, environment.

Shared by all scripts. Works on CUDA, Apple Silicon (MPS) and CPU; the timings are only comparable
between runs on the same hardware. GPU work is asynchronous, so every timer waits for the GPU
(`sync`) before reading the clock.
"""

import os
import platform
import resource
import subprocess
import sys
import threading
import time

import numpy as np
import sklearn
import torch
import transformers


def sync(device):
    """Wait until all queued GPU work on `device` is done (no-op on CPU)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class Timer:
    """Wall-clock seconds of a `with` block, GPU work included: `with Timer(device) as t: ...; t.seconds`."""

    def __init__(self, device):
        self.device = device
        self.seconds = None

    def __enter__(self):
        sync(self.device)
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        sync(self.device)
        self.seconds = time.perf_counter() - self._start


class PeakMemory:
    """Peak memory during a `with` block, in GB: `with PeakMemory(device) as m: ...; m.result`.

    cuda: peak of the memory held by tensors (exact), and of the memory reserved by the allocator.
    mps:  no peak counter exists: the memory held by the Metal driver is sampled every
          `interval` seconds in a background thread (approximate, includes the allocator's cache).
    cpu:  peak resident memory of the whole process since it started (not of the block alone).
    """

    def __init__(self, device, interval=0.05):
        self.device, self.interval = device, interval
        self.result = None

    def __enter__(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
            self._peak = torch.mps.driver_allocated_memory()
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._sample, daemon=True)
            self._thread.start()
        return self

    def _sample(self):
        while not self._stop.wait(self.interval):
            self._peak = max(self._peak, torch.mps.driver_allocated_memory())

    def __exit__(self, *exc):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            self.result = {
                "peak_gb": torch.cuda.max_memory_allocated(self.device) / 1e9,
                "peak_reserved_gb": torch.cuda.max_memory_reserved(self.device) / 1e9,
                "method": "cuda max_memory_allocated (exact)",
            }
        elif self.device.type == "mps":
            torch.mps.synchronize()
            self._stop.set()
            self._thread.join()
            self._peak = max(self._peak, torch.mps.driver_allocated_memory())
            self.result = {"peak_gb": self._peak / 1e9,
                           "method": f"mps driver memory sampled every {self.interval}s (approximate)"}
        else:
            # ru_maxrss is in bytes on macOS, in kilobytes on Linux
            maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            scale = 1 if sys.platform == "darwin" else 1024
            self.result = {"peak_gb": maxrss * scale / 1e9, "method": "cpu process peak RSS since start"}


def training_summary(fit_seconds, samples_processed, peak_memory, gpu_hourly_rate=None, extraction_seconds=0.0):
    """Training efficiency of one run, as a dict.

    fit_seconds: the training loop (with per-epoch validation if any). samples_processed: training
    examples x epochs, or None when it has no meaning (logistic regression). extraction_seconds:
    embedding extraction of the training set for frozen encoders (0 when fine-tuning, None if unknown);
    it counts in the total time and the cost. Cost = total hours x gpu_hourly_rate (USD), if given.
    """
    total = fit_seconds + extraction_seconds if extraction_seconds is not None else None
    return {
        "fit_seconds": round(fit_seconds, 2),
        "embedding_extraction_seconds": None if extraction_seconds is None else round(extraction_seconds, 2),
        "total_seconds": None if total is None else round(total, 2),
        "samples_per_s": round(samples_processed / fit_seconds, 1) if samples_processed else None,
        "peak_memory": peak_memory,
        "gpu_hourly_rate_usd": gpu_hourly_rate,
        "estimated_cost_usd": round(total / 3600 * gpu_hourly_rate, 4) if gpu_hourly_rate and total else None,
    }


def model_size(modules, extra_trainable_bytes=0):
    """Size of the model's parameters and buffers in MB, as stored in memory (no file written).

    modules: the torch modules the model is made of (encoder, pooling, head). Trainable = the
    parameters with requires_grad (for LoRA, the adapters). extra_trainable_bytes: weights kept
    outside torch, e.g. a scikit-learn logistic regression.
    """
    total = trainable = extra_trainable_bytes
    dtypes = set()
    for module in modules:
        for p in module.parameters():
            total += p.numel() * p.element_size()
            dtypes.add(str(p.dtype).replace("torch.", ""))
            if p.requires_grad:
                trainable += p.numel() * p.element_size()
        for b in module.buffers():
            total += b.numel() * b.element_size()
    return {"total_mb": round(total / 1e6, 2), "trainable_mb": round(trainable / 1e6, 3), "dtypes": sorted(dtypes)}


def _predicted_classes(logits):
    """Class ids, on the CPU, from logits or probabilities (torch tensor or numpy array) [batch, classes]."""
    if torch.is_tensor(logits):
        return logits.argmax(dim=-1).cpu().numpy()
    return np.asarray(logits).argmax(axis=-1)


def benchmark_inference(preprocess, forward, texts, device, labels=None,
                        latency_n=200, warmup=20, batch_size=32):
    """Inference latency and throughput, from raw text to predicted class.

    preprocess(list of str) -> model inputs on `device` (tokenization and copy to the device).
    forward(inputs) -> logits or probabilities [batch, num_classes] (tensor or numpy).
    texts: the messages to run (the same fixed list for every model, e.g. the test set).

    Latency: batch size 1, the first `latency_n` texts one by one, after `warmup` untimed ones;
    p50/p95 of the total, and the medians of its two parts. Throughput: all `texts` in batches of
    `batch_size`, after a warm-up batch. With labels, the accuracy of the throughput pass is
    returned too: it should equal the test accuracy (checks that the benchmarked model is the
    evaluated one).
    """
    def run(batch):
        inputs = preprocess(batch)
        return _predicted_classes(forward(inputs))

    with torch.inference_mode(), PeakMemory(device) as memory:
        for text in texts[:warmup]:
            run([text])
        run(texts[:batch_size])

        total_ms, preprocess_ms, model_ms = [], [], []
        for text in texts[:latency_n]:
            sync(device)
            start = time.perf_counter()
            inputs = preprocess([text])
            sync(device)
            middle = time.perf_counter()
            _predicted_classes(forward(inputs))  # copying the prediction to the CPU waits for the GPU
            end = time.perf_counter()
            total_ms.append((end - start) * 1e3)
            preprocess_ms.append((middle - start) * 1e3)
            model_ms.append((end - middle) * 1e3)

        predictions = []
        with Timer(device) as timer:
            for start in range(0, len(texts), batch_size):
                predictions.append(run(texts[start:start + batch_size]))
        predictions = np.concatenate(predictions)

    result = {
        "latency_batch_1": {
            "n": len(total_ms),
            "warmup": warmup,
            "p50_ms": round(float(np.percentile(total_ms, 50)), 2),
            "p95_ms": round(float(np.percentile(total_ms, 95)), 2),
            "mean_ms": round(float(np.mean(total_ms)), 2),
            "preprocess_p50_ms": round(float(np.percentile(preprocess_ms, 50)), 2),
            "model_p50_ms": round(float(np.percentile(model_ms, 50)), 2),
        },
        "throughput": {
            "batch_size": batch_size,
            "n": len(texts),
            "seconds": round(timer.seconds, 2),
            "samples_per_s": round(len(texts) / timer.seconds, 1),
        },
        "peak_memory": memory.result,
    }
    if labels is not None:
        result["accuracy_check"] = float((predictions == np.asarray(labels)).mean())
    return result


def free_memory(device):
    """Give the memory cached by the GPU allocator back (before measuring inference memory)."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


# ---------- environment ----------

def _command(args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _cpu_name():
    if sys.platform == "darwin":
        return _command(["sysctl", "-n", "machdep.cpu.brand_string"])
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _ram_gb():
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (ValueError, OSError, AttributeError):
        return None


def environment_info(device):
    """Hardware and software of this run, and the git commit of the code (dirty = uncommitted changes)."""
    commit = _command(["git", "rev-parse", "HEAD"])
    status = _command(["git", "status", "--porcelain", "--untracked-files=no"])
    info = {
        "device": str(device),
        "cpu": _cpu_name(),
        "cpu_threads": torch.get_num_threads(),
        "ram_gb": _ram_gb(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "scikit-learn": sklearn.__version__,
        "git_commit": commit,
        "git_dirty": None if status is None else bool(status),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update({
            "gpu": props.name,
            "gpu_memory_gb": round(props.total_memory / 1e9, 1),
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "nvidia_driver": _command(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
        })
    elif device.type == "mps":
        info.update({"gpu": f"{info['cpu']} (unified memory)", "gpu_memory_gb": info["ram_gb"]})
    return info
