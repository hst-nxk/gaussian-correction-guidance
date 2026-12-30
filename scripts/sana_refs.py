#!/usr/bin/env python
"""Reference statistics of MJHQ-30K for SANA, from the archive of the dataset (not unpacked).

  python scripts/sana_refs.py --meta data/mjhq/meta_data.json --zip data/mjhq/mjhq30k_imgs.zip --split 1000 \\
      --out-sel refs/mjhq_sel.pt --out-eval refs/mjhq_eval.pt

As in the AREX paper (App. E), the first 1,000 prompts of meta_data.json are the held-out split and FID is computed on the
other 29,000, each split against the statistics of its own images.  Images are read as in the SANA toolkit
(github.com/NVlabs/Sana @ e32b520, tools/metrics/pytorch-fid/compute_fid.py): Resize(512) and CenterCrop(512) of
torchvision on the PIL image, then the features of metrics.ToolkitInceptionDetector.  dinov2 uses the same 512 x 512
images with the package's usual FD_DINOv2 preprocessing."""
import argparse
import io
import json
import os
import sys
import zipfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import metrics, runner, utils  # noqa: E402


class MJHQImages(torch.utils.data.Dataset):
    """Reference images in the order of meta_data.json as (3, 512, 512) uint8."""

    def __init__(self, meta, archive, size=512):
        from torchvision import transforms as T
        with open(meta, encoding="utf-8") as f:
            self.names = [f"{v['category']}/{k}.jpg" for k, v in json.load(f).items()]
        self.archive, self.zip = archive, None
        self.tf = T.Compose([T.Resize(size), T.CenterCrop(size)])

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        from PIL import Image
        if self.zip is None:                                 # one handle per worker process
            self.zip = zipfile.ZipFile(self.archive)
        img = Image.open(io.BytesIO(self.zip.read(self.names[i])))
        if img.mode != "RGB":
            raise ValueError(f"{self.names[i]}: mode {img.mode}, the toolkit asserts RGB")
        return torch.from_numpy(np.array(self.tf(img))).permute(2, 0, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--meta", default="data/mjhq/meta_data.json")
    p.add_argument("--zip", default="data/mjhq/mjhq30k_imgs.zip")
    p.add_argument("--split", type=int, default=1000, help="size of the held-out split (the first prompts)")
    p.add_argument("--out-sel", required=True)
    p.add_argument("--out-eval", required=True)
    p.add_argument("--metrics", default="inception-pt,dinov2")
    p.add_argument("--inception", default="ckpt/inception-2015-12-05.pt", help="the toolkit's weights lie next to it")
    p.add_argument("--batch", type=int, default=50)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="only the first images (tests)")
    a = p.parse_args()
    utils.setup_torch()
    device = utils.pick_device(0)
    dets = runner.build_detectors(a.metrics, a.inception, device)
    ds = MJHQImages(a.meta, a.zip)
    n = min(a.limit or len(ds), len(ds))
    if a.split % a.batch:
        raise SystemExit("--split must be a multiple of --batch")
    acc = [{d.name: metrics.StatsAccumulator(d.dim, device) for d in dets} for _ in range(2)]
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, range(n)), batch_size=a.batch, shuffle=False,
                                         num_workers=a.workers)
    for b, u8 in enumerate(loader):
        part = acc[0] if b * a.batch < a.split else acc[1]
        for d in dets:
            part[d.name].add(d.image_features(u8) if d.name == "inception-pt" else d.features(u8))
        if b % 100 == 0:
            utils.log(f"{b * a.batch + len(u8)}/{n} images")
    for part, out, rng in ((acc[0], a.out_sel, (0, min(a.split, n))), (acc[1], a.out_eval, (a.split, n))):
        ref = {}
        for name, st in part.items():
            if st.n != rng[1] - rng[0]:
                raise RuntimeError(f"{out}: {st.n} images, {rng[1] - rng[0]} expected")
            mu, sigma = metrics.mu_sigma(st.n, st.s1.cpu(), st.s2.cpu())
            ref[name] = {"mu": mu, "sigma": sigma, "n": st.n, "source": f"MJHQ-30K images {rng[0]} to {rng[1] - 1}"}
        utils.torch_save_atomic(ref, out)
        utils.log(f"-> {out}: " + ", ".join(f"{k} of {v['n']} images" for k, v in ref.items()))


if __name__ == "__main__":
    main()
