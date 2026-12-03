#!/usr/bin/env python
"""Sample with one method and keep what the metrics need (no images by default).

Each rank (torchrun) takes seeds[rank::world] and writes <out>/rank<r>_of<w>.pt with float64 feature statistics
(Inception, DINOv2), float16 Inception pool features (precision / recall), Inception probabilities (IS), the
labels, NFE, network forward passes per sample and wall-clock times.  scripts/evaluate.py merges the ranks.

Examples
  # DPM-Solver++(2M) + GC at 5 NFE on EDM CIFAR-10 (unconditional VP), 50k samples on 8 GPUs
  torchrun --standalone --nproc_per_node=8 scripts/sample.py --model edm-cifar10-uncond-vp \\
      --stats stats/cifar10.pt --solver dpmpp2m --gc --nfe 5 --seeds 0-49999 --out runs/cifar10/uvp/2m_gc_5/s0
  # + Gaussian guidance w = 0.1 on t in [0.1, 0.7]
  ... --gg 0.1 --gg-interval 0.1,0.7
  # AREX (AB2) with its residual profile and the rho selected on held-out seeds
  ... --solver arex --arex-scheme ab2 --profile profiles/otcfm.pt --arex-rho-from profiles/otcfm_rho_ab2.json
"""
import argparse
import dataclasses
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import cli, runner, utils  # noqa: E402
from gcgg.sampling import Sampler  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_model_args(p)
    cli.add_gauss_args(p)
    cli.add_method_args(p)
    o = p.add_argument_group("run")
    o.add_argument("--seeds", default="0-49999")
    o.add_argument("--batch", type=int, default=250)
    o.add_argument("--out", required=True)
    o.add_argument("--metrics", default="inception,dinov2", help="detectors run on the fly ('' = none)")
    o.add_argument("--inception", default="ckpt/inception-2015-12-05.pt")
    o.add_argument("--no-pool", action="store_true", help="do not keep pool features (no precision / recall)")
    o.add_argument("--save-npz", action="store_true", help="also keep all uint8 images (ADM-evaluator npz)")
    o.add_argument("--save-grid", type=int, default=64, help="PNG grid of the first images of rank 0 (0 = none)")
    o.add_argument("--timing", action="store_true", help="synchronised timers: network vs solver overhead")
    o.add_argument("--skip-existing", action="store_true")
    o.add_argument("--thermal", action="store_true", help="laptop GPU guard (66/61 C, duty 0.35); off on servers")
    a = p.parse_args()

    rank, world, local = utils.dist_env()
    device = utils.pick_device(local)
    utils.setup_torch()
    seeds = utils.parse_range(a.seeds)
    os.makedirs(a.out, exist_ok=True)
    if a.skip_existing and os.path.isfile(os.path.join(a.out, f"rank{rank:02d}_of{world:02d}.pt")):
        utils.log(f"{a.out}: rank {rank} done, skipping", rank)
        return
    method = cli.method_from_args(a)
    model, G, gnet, profile, alpha = cli.load_from_args(a, device)
    sampler = Sampler(model, method, G, gnet, a.labels, profile, alpha)
    dets = runner.build_detectors(a.metrics, a.inception, device)
    if rank == 0:
        md = dataclasses.asdict(method)
        md["terms"] = [repr(t) for t in method.terms]
        utils.save_json({"args": vars(a), "method": md, "tag": method.tag(), "model": model.name,
                         "gauss": cli.gauss_desc(a, G), "sigmas": sampler.sig, "world": world, "n_seeds": len(seeds)},
                        os.path.join(a.out, "config.json"))
        utils.log(f"{model.name} | {method.tag()} | grid {['%.4g' % s for s in sampler.sig]} | {len(seeds)} seeds "
                  f"on {world} rank(s)")
    timer = utils.Timer(sync=a.timing)
    runner.run(lambda bs: sampler.sample(bs, timer if a.timing else None), model, seeds[rank::world], a.out, rank,
               world, a.batch, dets, method.tag(), extra_models=[gnet] if gnet is not None else [],
               save_npz=a.save_npz, save_grid=a.save_grid, timer=timer,
               thermal=utils.Thermal() if a.thermal else None, keep_pool=not a.no_pool)


if __name__ == "__main__":
    main()
