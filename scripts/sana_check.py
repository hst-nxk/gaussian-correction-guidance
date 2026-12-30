#!/usr/bin/env python
"""SANA on the real checkpoint with the installed libraries, against SanaPipeline itself (diffusers):

  text     the stored embeddings of the first 25 prompts (scripts/sana_text.py) against SanaPipeline.encode_prompt
  sampler  our DPM-Solver++(2M) and our UniPC of order 2 against SanaPipeline.__call__ with the factory scheduler and
           with UniPCMultistepScheduler of the same configuration: same noise and embeddings, transformer in fp32 (in
           bf16 the pipeline's own latents move by a few percent when the noise is scaled by 1 + 1e-6)
  images   SanaModel.decode against the images of the pipeline

  python scripts/sana_check.py --ckpt ckpt/sana-600m-512 --prompts data/sana/mjhq

Exit status 1 if one of them disagrees.  tests/test_sana.py has these comparisons, and those with the official AREX
scripts and the FID toolkit of SANA, on a tiny random model."""
import argparse
import gc
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import utils  # noqa: E402
from gcgg.guidance import Term  # noqa: E402
from gcgg.models import sana  # noqa: E402
from gcgg.sampling import Method, Sampler  # noqa: E402

TEXT_TOL, LATENT_TOL, IMAGE_TOL = 5e-3, 1e-3, 1              # relative, relative, grey levels of 255


def rel(a, b):
    a, b = a.to(torch.float64).reshape(-1), b.to(torch.float64).reshape(-1)
    return float((a - b).norm() / b.norm())


def check_text(pipe, text, device, n=25):
    """Largest relative difference of a stored embedding; infinite if a mask or a prompt's length differs."""
    n = min(n, text.n)
    pe, pm, ne, nm = sana.encode(pipe, text.prompts[:n], device)
    emb, mask = text.batch(range(n), device)
    if not torch.equal(mask, torch.cat([nm, pm]).to(mask.dtype)):
        return float("inf")
    ref = torch.cat([ne, pe])
    return max(rel(e[m > 0], r[m > 0]) for e, r, m in zip(emb, ref, mask))


def check_sampler(pipe, model, solver, nfe, n=4, guidance=4.5):
    """(relative difference of the latents, largest difference of the 8-bit images decoded from the same latents)."""
    from diffusers import UniPCMultistepScheduler
    labels = list(range(n))
    emb, mask = model.text.batch(labels, model.device)
    noise = model.noise(labels)
    size = model.shape[-1] * pipe.vae_scale_factor
    factory = pipe.scheduler
    if solver == "unipc":
        pipe.scheduler = UniPCMultistepScheduler.from_config(factory.config)
    ref, img = (pipe(prompt=None, negative_prompt=None, prompt_embeds=emb[n:], prompt_attention_mask=mask[n:],
                     negative_prompt_embeds=emb[:n], negative_prompt_attention_mask=mask[:n], num_inference_steps=nfe,
                     guidance_scale=guidance, height=size, width=size, latents=noise.clone(), output_type=out).images
                for out in ("latent", "np"))
    pipe.scheduler = factory
    m = Method(solver=solver, order=2, variant="bh2", nfe=nfe, terms=[Term("cfg", guidance - 1.0)])
    y, _, count = Sampler(model, m).sample(labels)
    if count != nfe:
        raise RuntimeError(f"{solver}: {count} evaluations instead of {nfe}")
    ours = model.decode(ref.reshape(n, -1)).permute(0, 2, 3, 1).cpu().float()
    return rel(y, ref), float((ours - torch.from_numpy(img * 255).round()).abs().max())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="ckpt/sana-600m-512")
    p.add_argument("--prompts", default="data/sana/mjhq")
    p.add_argument("--nfes", default="4,5")
    a = p.parse_args()
    import diffusers
    import transformers
    utils.setup_torch()
    device = utils.pick_device(0)
    print(f"torch {torch.__version__}, diffusers {diffusers.__version__}, transformers {transformers.__version__}, "
          f"{device}")
    failed = []

    def report(name, value, tol):
        failed.extend([name] if not value <= tol else [])
        print(f"{'ok  ' if value <= tol else 'FAIL'} {name}: {value:.2e} (at most {tol:g})", flush=True)

    pipe = sana.load_pipeline(a.ckpt, device, parts=("text",))
    report("text embeddings, relative difference", check_text(pipe, sana.PromptSet(a.prompts), device), TEXT_TOL)
    del pipe
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    pipe = sana.load_pipeline(a.ckpt, device, parts=("transformer", "vae"))
    model = sana.SanaModel(a.ckpt, a.prompts, device, pipe=pipe)
    with model.network_dtype(torch.float32):
        for solver in ("dpmpp2m", "unipc"):
            for nfe in utils.parse_range(a.nfes):
                lat, img = check_sampler(pipe, model, solver, nfe)
                report(f"{solver}, NFE {nfe}, latents, relative difference", lat, LATENT_TOL)
                report(f"{solver}, NFE {nfe}, images, largest difference in grey levels", img, IMAGE_TOL)
    if failed:
        raise SystemExit(f"{len(failed)} of the checks failed")
    print("SANA agrees with SanaPipeline")


if __name__ == "__main__":
    main()
