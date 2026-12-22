"""GPU thermal guard for runs on a laptop GPU.

A single `nvidia-smi -lms 500` process streams the temperature every 0.5 s; a reader thread keeps the latest value.
`Thermal.step(dt)` is called after every training iteration / sampling step:
  * duty cycling: sleeps (1/duty - 1) * dt so that the GPU computes only a fraction `duty` of the wall time;
  * hard pause: if the temperature reaches `max_t`, block (after synchronising) until it is back to `resume_t`.
The highest temperature ever read is kept in `Thermal.peak` and printed by `close()`.
"""
import subprocess, threading, time


class Thermal:
    def __init__(self, max_t=77, resume_t=65, duty=0.6, verbose=True):
        self.max_t, self.resume_t, self.duty, self.verbose = max_t, resume_t, duty, verbose
        self.temp, self.peak, self.pauses = 0, 0, 0
        self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits", "-lms", "500"],
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.th = threading.Thread(target=self._read, daemon=True); self.th.start()
        t0 = time.time()
        while self.temp == 0 and time.time() - t0 < 10: time.sleep(0.1)
        if self.temp == 0: raise RuntimeError("cannot read GPU temperature: refusing to run without a thermal guard")

    def _read(self):
        for line in self.p.stdout:
            try:
                self.temp = int(line.strip().split()[0]); self.peak = max(self.peak, self.temp)
            except (ValueError, IndexError):
                pass

    def step(self, dt=0.0, sync=None):
        if self.duty < 1 and dt > 0: time.sleep(dt * (1 / self.duty - 1))
        if self.temp >= self.max_t:
            if sync: sync()
            self.pauses += 1
            if self.verbose: print(f"  [thermal] {self.temp}C >= {self.max_t}C, pausing until {self.resume_t}C", flush=True)
            while self.temp > self.resume_t: time.sleep(0.5)

    def close(self):
        self.p.terminate()
        print(f"  [thermal] peak GPU temperature {self.peak}C, {self.pauses} pauses", flush=True)
        return self.peak
