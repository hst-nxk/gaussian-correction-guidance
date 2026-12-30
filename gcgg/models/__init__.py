"""Model registry.  load_model(name) returns a models.base.DiffusionModel.

Names (checkpoint files are looked up in --ckpt-dir, see download_checkpoints.sh):
  edm-cifar10-{uncond,cond}-{vp,ve}   EDM CIFAR-10 pickles                       (third_party/edm)
  edm2-img64-s[-<preset>]             EDM2 ImageNet-64 pickles: edm2-img64-s (FID preset, EMA 0.075),
                                      edm2-img64-s-autog (EMA 0.045, the autoguidance-FID main model),
                                      edm2-img64-xs-autog (EMA 0.110 XS guide)  (third_party/edm2)
  edm:<file.pkl> / edm2:<file.pkl>    any EDM / EDM2 pickle in the checkpoint directory (or a path)
  cfm-cifar10-{icfm,otcfm,fm}         TorchCFM CIFAR-10 flow-matching models      (third_party/conditional-flow-matching)
  sit-xl2-256                         SiT-XL/2 ImageNet-256 + SD VAE               (third_party/SiT)
  ddpm-cifar10                        google/ddpm-cifar10-32 (diffusers)
  sana-600m-512                       SANA-0.6B at 512 x 512, prompts as labels (diffusers; prompts=<directory>)
"""
import os

EDM2_FILES = {                                                     # presets of EDM2's generate_images.py
    "edm2-img64-s": "edm2-img64-s-1073741-0.075.pkl",              # FID preset (FID 1.58 with Heun-32)
    "edm2-img64-s-autog": "edm2-img64-s-1073741-0.045.pkl",        # autoguidance (FID): main model
    "edm2-img64-xs-autog": "edm2-img64-xs-0134217-0.110.pkl",      # autoguidance (FID): guiding model, guidance 1.70
    "edm2-img64-s-autog-dino": "edm2-img64-s-1073741-0.105.pkl",   # autoguidance (FD_DINOv2): main model
    "edm2-img64-xs-autog-dino": "edm2-img64-xs-0134217-0.175.pkl", # autoguidance (FD_DINOv2): guide, guidance 2.20
}
CFM_FILES = {"cfm-cifar10-icfm": "cfm_cifar10_weights_step_400000.pt",
             "cfm-cifar10-otcfm": "otcfm_cifar10_weights_step_400000.pt",
             "cfm-cifar10-fm": "fm_cifar10_weights_step_400000.pt"}


def _path(ckpt_dir, f):
    return f if os.path.isabs(f) or os.path.exists(f) else os.path.join(ckpt_dir, f)


def load_model(name, ckpt_dir="ckpt", third_party="third_party", device="cuda", **kw):
    if name.startswith("edm-cifar10-"):
        from .edm import EDMModel
        f = f"edm-cifar10-32x32-{name[len('edm-cifar10-'):]}.pkl"
        return EDMModel(_path(ckpt_dir, f), os.path.join(third_party, "edm"), device, name=name)
    if name.startswith("edm:"):
        from .edm import EDMModel
        return EDMModel(_path(ckpt_dir, name[4:]), os.path.join(third_party, "edm"), device)
    if name in EDM2_FILES or name.startswith("edm2:"):
        from .edm import EDM2Model
        f = EDM2_FILES.get(name, name[5:])
        pk = {k: kw[k] for k in ("pag_blocks",) if k in kw and kw[k] is not None}
        return EDM2Model(_path(ckpt_dir, f), os.path.join(third_party, "edm2"), device, name=name, **pk)
    if name in CFM_FILES:
        from .torchcfm import TorchCFMModel
        return TorchCFMModel(_path(ckpt_dir, CFM_FILES[name]), os.path.join(third_party, "conditional-flow-matching"),
                             device, name=name)
    if name == "sit-xl2-256":
        from .sit import SiTModel
        pk = {k: kw[k] for k in ("vae", "vae_path", "precision", "pag_layers") if k in kw and kw[k] is not None}
        return SiTModel(_path(ckpt_dir, "SiT-XL-2-256.pt"), os.path.join(third_party, "SiT"), device, **pk)
    if name == "ddpm-cifar10":
        from .ddpm_hf import DDPMCifarModel
        local = os.path.join(ckpt_dir, "ddpm-cifar10-32")
        return DDPMCifarModel(local if os.path.isdir(local) else "google/ddpm-cifar10-32", device,
                              **({"precision": kw["precision"]} if kw.get("precision") else {}))
    if name == "sana-600m-512":
        from .sana import SanaModel
        pk = {"precision": kw["precision"]} if kw.get("precision") else {}
        return SanaModel(os.path.join(ckpt_dir, name), kw["prompts"], device, name=name, **pk)
    raise ValueError(f"unknown model {name}")
