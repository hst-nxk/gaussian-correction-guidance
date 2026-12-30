"""The sampling loop shared by scripts/sample.py and scripts/run_dpmv3.py: draw the seeds of this rank in batches,
decode, run the detectors, and write one rank file (see scripts/sample.py)."""
import os
import time

import numpy as np
import torch

from . import metrics, utils


def build_detectors(names, inception_path, device):
    dets = []
    names = [m for m in names.split(",") if m]
    if "inception" in names:
        dets.append(metrics.InceptionDetector(inception_path, device))
    if "inception-pt" in names:                              # the SANA toolkit's FID
        dets.append(metrics.ToolkitInceptionDetector(os.path.join(os.path.dirname(inception_path), metrics.PT_INCEPTION),
                                                     device))
    if "dinov2" in names:
        dets.append(metrics.DINOv2Detector(device))
    return dets


def run(sample_fn, model, seeds, out, rank, world, batch, dets, tag, extra_models=(), save_npz=False, save_grid=64,
        timer=None, thermal=None, keep_pool=True):
    """sample_fn(seed_list) -> (y (B, d), labels or None, nfe).  Writes <out>/rank<r>_of<w>.pt."""
    device = model.device
    timer = timer or utils.Timer(sync=False)
    fs = metrics.FeatureSet(dets, device, keep_pool=keep_pool)
    labels_all, npz, nfe, grid_done = [], [], None, save_grid == 0
    rows0 = model.rows + sum(m.rows for m in extra_models)
    t_start = time.time()
    try:
        for i in range(0, len(seeds), batch):
            bs = seeds[i:i + batch]
            t0 = time.time()
            with timer("sample"):
                y, labels, nfe_b = sample_fn(bs)
            if not torch.isfinite(y).all():
                raise FloatingPointError(f"non-finite samples in the batch starting at seed {bs[0]}")
            nfe = nfe_b if nfe is None else nfe
            with timer("decode"):
                u8 = model.decode(y)
            with timer("features"):
                fs.add(u8)
            if labels is not None:
                labels_all.append(labels.cpu())
            if save_npz:
                npz.append(u8.permute(0, 2, 3, 1).cpu().numpy())
            if not grid_done and rank == 0:
                save_image_grid(u8[:save_grid].cpu(), os.path.join(out, "grid.png"))
                grid_done = True
            if thermal is not None:
                thermal.step(time.time() - t0)
            if rank == 0 and (i // batch) % 10 == 0:
                done = min(i + batch, len(seeds))
                utils.log(f"{done}/{len(seeds)} samples on rank 0, {(time.time() - t_start) / done * 1000:.1f} ms/sample")
    finally:
        if thermal is not None:
            thermal.close()
    n = len(seeds)
    rows = model.rows + sum(m.rows for m in extra_models) - rows0
    st = fs.state()
    st.update({"seeds": torch.as_tensor(seeds), "labels": torch.cat(labels_all) if labels_all else None, "nfe": nfe,
               "forwards_per_sample": rows / max(n, 1), "timing": dict(timer.total), "timing_synced": timer.sync,
               "n": n, "tag": tag, "model": model.name,
               "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"})
    rank_file = os.path.join(out, f"rank{rank:02d}_of{world:02d}.pt")
    utils.torch_save_atomic(st, rank_file)
    if save_npz:
        np.savez(os.path.join(out, f"samples_rank{rank:02d}_of{world:02d}.npz"), arr_0=np.concatenate(npz),
                 seeds=np.asarray(seeds), labels=(st["labels"].numpy() if st["labels"] is not None else np.zeros(0)))
    utils.log(f"rank {rank}: {n} samples, NFE {nfe}, {st['forwards_per_sample']:.2f} forwards/sample, "
              f"{timer.total.get('sample', 0) / max(n, 1) * 1000:.2f} ms/sample sampling -> {rank_file}")
    return st


def save_image_grid(u8, path):
    from PIL import Image
    n = u8.shape[0]
    c = int(np.ceil(np.sqrt(n)))
    r = int(np.ceil(n / c))
    C, H, W = u8.shape[1:]
    canvas = np.zeros((r * H, c * W, 3), dtype=np.uint8)
    for k in range(n):
        canvas[(k // c) * H:(k // c + 1) * H, (k % c) * W:(k % c + 1) * W] = u8[k].permute(1, 2, 0).numpy()
    Image.fromarray(canvas).save(path)
