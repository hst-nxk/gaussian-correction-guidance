"""Small utilities: seeds and per-sample noise, torchrun environment, timing, output files, and a GPU thermal guard
for local smoke tests."""
import json
import os
import subprocess
import threading
import time

import numpy as np
import torch


# --------------------------------------------------------------------------------------------- seeds and noise


def parse_range(spec):
    """'0-49999' -> [0..49999];  '0,5,7' -> [0, 5, 7];  '0-9,20-29' -> both ranges."""
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


class StackedRandomGenerator:
    """One torch.Generator per sample seeded with the sample's seed (the EDM / EDM2 convention), so the noise of a
    sample does not depend on the batch it is drawn in and is shared by every method."""

    def __init__(self, device, seeds):
        self.generators = [torch.Generator(device).manual_seed(int(s) % (1 << 32)) for s in seeds]

    def randn(self, size, **kwargs):
        assert size[0] == len(self.generators)
        return torch.stack([torch.randn(size[1:], generator=g, **kwargs) for g in self.generators])

    def randint(self, *args, size, **kwargs):
        assert size[0] == len(self.generators)
        return torch.stack([torch.randint(*args, size=size[1:], generator=g, **kwargs) for g in self.generators])


# --------------------------------------------------------------------------------------------- distributed


def dist_env():
    """(rank, world_size, local_rank) from the torchrun environment; (0, 1, 0) otherwise.  No process group is
    created: every rank samples its own seeds and writes its own file."""
    return int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("LOCAL_RANK", 0))


def pick_device(local_rank=0):
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        return torch.device("cuda", local_rank)
    return torch.device("cpu")


def setup_torch(deterministic_matmul=True):
    """TF32 off (the Gaussian correction and the metrics use float32/float64 matrix products)."""
    torch.backends.cuda.matmul.allow_tf32 = not deterministic_matmul
    torch.backends.cudnn.allow_tf32 = not deterministic_matmul
    torch.backends.cudnn.benchmark = True


# --------------------------------------------------------------------------------------------- timing


class Timer:
    """Accumulates wall-clock time of code blocks; with sync=True it synchronises CUDA at both ends."""

    def __init__(self, sync=False):
        self.sync = sync and torch.cuda.is_available()
        self.total = {}

    def __call__(self, key):
        timer = self

        class _Block:
            def __enter__(self_):
                if timer.sync:
                    torch.cuda.synchronize()
                self_.t0 = time.perf_counter()

            def __exit__(self_, *exc):
                if timer.sync:
                    torch.cuda.synchronize()
                timer.total[key] = timer.total.get(key, 0.0) + time.perf_counter() - self_.t0
                return False

        return _Block()


# --------------------------------------------------------------------------------------------- files


def save_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def append_jsonl(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(obj, default=_json_default) + "\n")


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if torch.is_tensor(o):
        return o.tolist()
    return str(o)


def torch_save_atomic(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def log(msg, rank=0):
    if rank == 0:
        print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


# --------------------------------------------------------------------------------------------- thermal guard


class Thermal:
    """Duty-cycle and pause GPU work by temperature (for laptops; leave off on servers).

    Streams `nvidia-smi --query-gpu=temperature.gpu -lms 500`.  step(dt) sleeps dt * (1 - duty) / duty after a burst
    of length dt, and blocks while the temperature is at or above max_t until it drops to resume_t."""

    def __init__(self, max_t=66, resume_t=61, duty=0.35, gpu=0):
        self.max_t, self.resume_t, self.duty = max_t, resume_t, duty
        self.temp, self.peak = None, 0
        self.proc = subprocess.Popen(
            ["nvidia-smi", f"--id={gpu}", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits", "-lms", "500"],
            stdout=subprocess.PIPE, text=True)
        self.th = threading.Thread(target=self._read, daemon=True)
        self.th.start()
        t0 = time.time()
        while self.temp is None and time.time() - t0 < 10:
            time.sleep(0.1)
        if self.temp is None:
            self.close()
            raise RuntimeError("no GPU temperature reading; refusing to run without the thermal guard")

    def _read(self):
        for line in self.proc.stdout:
            try:
                self.temp = int(line.strip())
                self.peak = max(self.peak, self.temp)
            except ValueError:
                pass

    def step(self, dt):
        if self.duty < 1:
            time.sleep(dt * (1 - self.duty) / self.duty)
        if self.temp is not None and self.temp >= self.max_t:
            while self.temp is not None and self.temp > self.resume_t:
                time.sleep(0.5)

    def close(self):
        try:
            self.proc.terminate()
        except Exception:
            pass
        print(f"[thermal] peak GPU temperature {self.peak} C", flush=True)
