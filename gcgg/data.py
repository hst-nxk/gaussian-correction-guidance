"""Image sources for fitting the Gaussian models and for reference statistics.

  cifar10:<root>          CIFAR-10 training set via torchvision (downloaded into root)
  cifar10-test:<root>     CIFAR-10 test set
  npz:<file>              uint8 images in 'x' or 'arr_0' (N, H, W, 3) and optional labels in 'y' or 'arr_1'
                          (the ADM reference batches are of this form)
  folder:<root>           ImageNet-style class folders root/<class>/<image>; labels = index of the sorted class names
                          (the label order of ADM, DiT and SiT)
  zip:<file>              an EDM / EDM2 dataset zip (dataset_tool.py): images and dataset.json labels
  parquet:<glob>          parquet shards with an image column ({'bytes': ...}) and a label column (Hugging Face exports
                          such as benjamin-paine/imagenet-1k-256x256)

Images are returned as uint8 (3, H, W) tensors.  With `resolution`, images are brought to that size with ADM's
center_crop_arr ('center-crop-dhariwal' of EDM2's dataset_tool.py, used for ImageNet-64 and ImageNet-256)."""
import glob
import io
import json
import os
import zipfile

import numpy as np
import torch
from PIL import Image

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".JPEG", ".PNG", ".JPG")


def center_crop_arr(pil_image, image_size):
    """ADM's preprocessing (guided-diffusion/image_datasets.py)."""
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(tuple(x // 2 for x in pil_image.size), resample=Image.BOX)
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)
    arr = np.array(pil_image)
    cy = (arr.shape[0] - image_size) // 2
    cx = (arr.shape[1] - image_size) // 2
    return arr[cy:cy + image_size, cx:cx + image_size]


def _to_tensor(arr):
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, -1)
    return torch.from_numpy(np.ascontiguousarray(arr[:, :, :3])).permute(2, 0, 1)


def _prep(img, resolution):
    img = img.convert("RGB")
    if resolution is not None and img.size != (resolution, resolution):
        return _to_tensor(center_crop_arr(img, resolution))
    return _to_tensor(np.array(img))


class ArrayDataset(torch.utils.data.Dataset):
    def __init__(self, x, y=None, resolution=None):
        self.x, self.y, self.resolution = x, y, resolution

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        a = self.x[i]
        if a.shape[0] == 3 and a.shape[-1] != 3:
            a = a.transpose(1, 2, 0)
        t = _prep(Image.fromarray(a), self.resolution) if self.resolution and a.shape[0] != self.resolution else _to_tensor(a)
        return t, int(self.y[i]) if self.y is not None else -1


class FolderDataset(torch.utils.data.Dataset):
    def __init__(self, root, resolution=None):
        self.classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
        self.files = []
        for ci, c in enumerate(self.classes):
            for dirpath, _, files in os.walk(os.path.join(root, c)):
                self.files.extend((os.path.join(dirpath, f), ci) for f in sorted(files) if f.endswith(IMG_EXT))
        if not self.classes:                                    # flat folder without labels
            self.files = [(os.path.join(root, f), -1) for f in sorted(os.listdir(root)) if f.endswith(IMG_EXT)]
        self.resolution = resolution

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f, c = self.files[i]
        with Image.open(f) as img:
            return _prep(img, self.resolution), c


class ZipDataset(torch.utils.data.Dataset):
    def __init__(self, path, resolution=None):
        self.path, self.resolution, self._zf = path, resolution, None
        with zipfile.ZipFile(path) as zf:
            names = sorted(n for n in zf.namelist() if n.endswith(IMG_EXT))
            labels = {}
            if "dataset.json" in zf.namelist():
                meta = json.loads(zf.read("dataset.json"))
                if meta.get("labels"):
                    labels = {k: int(v) for k, v in meta["labels"]}
        self.items = [(n, labels.get(n, -1)) for n in names]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        if self._zf is None:
            self._zf = zipfile.ZipFile(self.path)
        n, c = self.items[i]
        with Image.open(io.BytesIO(self._zf.read(n))) as img:
            return _prep(img, self.resolution), c


class ParquetDataset(torch.utils.data.IterableDataset):
    """Streams parquet shards (split across DataLoader workers by file).  keep < 1 subsamples rows at random."""

    def __init__(self, pattern, resolution=None, keep=1.0, seed=0, image_col="image", label_col="label"):
        self.files = sorted(glob.glob(pattern))
        if not self.files:
            raise FileNotFoundError(pattern)
        self.resolution, self.keep, self.seed = resolution, keep, seed
        self.image_col, self.label_col = image_col, label_col

    def __iter__(self):
        import pyarrow.parquet as pq
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        for fi, f in enumerate(self.files):
            if fi % nw != wid:
                continue
            rng = np.random.default_rng(self.seed * 100003 + fi)
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                tab = pf.read_row_group(rg, columns=[self.image_col, self.label_col])
                imgs = tab.column(self.image_col).to_pylist()
                labs = tab.column(self.label_col).to_pylist()
                for im, lab in zip(imgs, labs):
                    if self.keep < 1.0 and rng.random() >= self.keep:
                        continue
                    b = im["bytes"] if isinstance(im, dict) else im
                    with Image.open(io.BytesIO(b)) as img:
                        yield _prep(img, self.resolution), int(lab)


def open_source(spec, resolution=None, max_images=None, seed=0):
    """Dataset for a source spec (see the module docstring).  max_images: a random subset of that size (seeded);
    for parquet sources, the keep fraction is taken from max_images / an estimate passed as 'parquet:<glob>@N'."""
    kind, _, arg = spec.partition(":")
    if kind in ("cifar10", "cifar10-test"):
        import torchvision
        ds = torchvision.datasets.CIFAR10(arg or "data", train=(kind == "cifar10"), download=True)
        base = ArrayDataset(ds.data, np.asarray(ds.targets))
    elif kind == "npz":
        z = np.load(arg)
        x = z["x"] if "x" in z else z["arr_0"]
        y = z["y"] if "y" in z else (z["arr_1"] if "arr_1" in z else None)
        base = ArrayDataset(x, y, resolution)
    elif kind == "folder":
        base = FolderDataset(arg, resolution)
    elif kind == "zip":
        base = ZipDataset(arg, resolution)
    elif kind == "parquet":
        pattern, _, total = arg.partition("@")
        keep = 1.0
        if max_images and total:
            keep = min(1.0, max_images / float(total))
        return ParquetDataset(pattern, resolution, keep=keep, seed=seed)
    else:
        raise ValueError(f"unknown data source {spec}")
    if max_images and max_images < len(base):
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(base), generator=g)[:max_images].sort().values.tolist()
        return torch.utils.data.Subset(base, idx)
    return base


def loader(ds, batch_size=256, workers=8):
    it = isinstance(ds, torch.utils.data.IterableDataset)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers,
                                       drop_last=False, pin_memory=torch.cuda.is_available(),
                                       persistent_workers=False if workers == 0 else (not it))
