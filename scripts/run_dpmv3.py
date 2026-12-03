#!/usr/bin/env python
"""DPM-Solver-v3 (Zheng et al., 2023) on EDM CIFAR-10 (unconditional VP) with its official code and empirical model
statistics (EMS), writing the same rank files as sample.py.  Settings of the official sample.py / sample.sh:
logSNR time steps from 80 to 0.002, order 3, p_pseudo for <= 5 steps, corrector for <= 6 steps,
lower_order_final; EMS 0.002_80.0_1200_1024 below 10 steps and 0.002_80.0_120_4096 otherwise.  The output is the
state at sigma = 0.002 (no extra denoising step), NFE = steps.  The noise uses our per-sample seeds (shared with every
other method) instead of the official global seed.

  torchrun --standalone --nproc_per_node=8 scripts/run_dpmv3.py --nfe 5 --seeds 0-49999 \\
      --stats-root third_party/DPM-Solver-v3/codebases/edm/statistics --out runs/cifar10/uvp/dpmv3_5/s0
The EMS directories are distributed on Google Drive by the authors (see README)."""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import runner, utils  # noqa: E402
from gcgg.models import load_model  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="edm-cifar10-uncond-vp")
    p.add_argument("--ckpt-dir", default="ckpt")
    p.add_argument("--third-party", default="third_party")
    p.add_argument("--stats-root", default="third_party/DPM-Solver-v3/codebases/edm/statistics")
    p.add_argument("--nfe", type=int, required=True)
    p.add_argument("--order", type=int, default=3)
    p.add_argument("--seeds", default="0-49999")
    p.add_argument("--batch", type=int, default=250)
    p.add_argument("--out", required=True)
    p.add_argument("--metrics", default="inception,dinov2")
    p.add_argument("--inception", default="ckpt/inception-2015-12-05.pt")
    p.add_argument("--labels", default="balanced")
    p.add_argument("--timing", action="store_true")
    p.add_argument("--skip-existing", action="store_true")
    a = p.parse_args()
    rank, world, local = utils.dist_env()
    if a.skip_existing and os.path.isfile(os.path.join(a.out, f"rank{rank:02d}_of{world:02d}.pt")):
        utils.log(f"{a.out}: rank {rank} done, skipping", rank)
        return
    device = utils.pick_device(local)
    utils.setup_torch()
    model = load_model(a.model, a.ckpt_dir, a.third_party, device)
    v3_dir = os.path.abspath(os.path.join(a.third_party, "DPM-Solver-v3", "codebases", "edm"))
    sys.path.insert(1, v3_dir)                          # after third_party/edm (torch_utils of the EDM pickles)
    from samplers.dpm_solver_v3 import DPM_Solver_v3
    from samplers.utils import NoiseScheduleEDM
    sub = "0.002_80.0_1200_1024" if a.nfe < 10 else "0.002_80.0_120_4096"
    stats_dir = os.path.join(a.stats_root, model.name.replace("edm-cifar10-", "edm-cifar10-32x32-"), sub)
    if not os.path.isdir(stats_dir):
        raise SystemExit(f"missing EMS directory {stats_dir}")
    solver = DPM_Solver_v3(stats_dir, NoiseScheduleEDM(), steps=a.nfe, t_start=80.0, t_end=0.002, skip_type="logSNR",
                           device=str(device))
    from gcgg.sampling import make_labels
    from gcgg.utils import StackedRandomGenerator

    def sample_fn(seeds):
        B = len(seeds)
        rnd = StackedRandomGenerator(device, seeds)
        z = rnd.randn([B, *model.shape], device=device).to(torch.float64) * 80.0
        labels = make_labels(model, seeds, rnd, a.labels)
        calls = [0]

        def model_fn(x, t):
            calls[0] += 1
            s = float(t.reshape(-1)[0])
            D = model.denoise(x.reshape(B, -1), s, labels).reshape(x.shape)
            return (x - D) / s
        with torch.no_grad():
            x = solver.sample(model_fn, z, order=a.order, p_pseudo=a.nfe <= 5, use_corrector=a.nfe <= 6,
                              c_pseudo=False, lower_order_final=True)
        return x.reshape(B, -1), labels, calls[0]

    seeds = utils.parse_range(a.seeds)
    os.makedirs(a.out, exist_ok=True)
    tag = f"dpmv3-o{a.order}_nfe{a.nfe}"
    if rank == 0:
        utils.save_json({"args": vars(a), "tag": tag, "model": model.name, "method": {"solver": "dpmv3", "nfe": a.nfe},
                         "world": world, "n_seeds": len(seeds), "ems": stats_dir}, os.path.join(a.out, "config.json"))
    dets = runner.build_detectors(a.metrics, a.inception, device)
    runner.run(sample_fn, model, seeds[rank::world], a.out, rank, world, a.batch, dets, tag,
               timer=utils.Timer(sync=a.timing))


if __name__ == "__main__":
    main()
