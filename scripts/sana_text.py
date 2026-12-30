#!/usr/bin/env python
"""Text embeddings of a prompt set for SANA, computed once with SanaPipeline.encode_prompt as the official AREX scripts call
it (instruction prefix of the pipeline, 300 tokens, no caption cleaning, bf16, batches of 25 prompts in order), so that
the sampling jobs do not need the 5 GB text encoder.

  python scripts/sana_text.py --prompts mjhq --meta data/mjhq/meta_data.json --out data/sana/mjhq     (30,000 prompts)
  python scripts/sana_text.py --prompts templates --out data/sana/templates                           (2,000 prompts)

mjhq: the prompts of MJHQ-30K in the order of meta_data.json, the order of the SANA toolkit and of AREX.  templates: the
synthetic prompts of AREX's self-samples.  Output directory (read by models.sana.PromptSet): tokens.bin (embeddings of the
valid tokens, bf16 stored as int16), offsets.npy, null.npy (the empty negative prompt), prompts.json and, written last,
meta.json."""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gcgg import utils  # noqa: E402
from gcgg.models import sana  # noqa: E402

META_SHA256 = "db9cc0a0c637adbb16eda4c644e46dd23b63111f70434649d66a601e0f0eef30"   # playgroundai/MJHQ-30K @ 15b0a65


def valid_tokens(emb, mask):
    """List of the (n_i, dim) embeddings of the unmasked positions, which must be the first n_i positions."""
    n = mask.sum(1)
    if not (mask == (torch.arange(mask.shape[1], device=mask.device)[None] < n[:, None])).all():
        raise ValueError("the valid tokens are not a prefix of the sequence")
    return [e[:k].cpu() for e, k in zip(emb, n.tolist())]


def write_prompt_set(pipe, prompts, out, device, batch=25, name=""):
    """Encode the prompts and write the directory `out`; returns the number of tokens per prompt."""
    os.makedirs(out, exist_ok=True)
    offsets, null = [0], None
    with open(os.path.join(out, "tokens.bin"), "wb") as f:
        for i in range(0, len(prompts), batch):
            pe, pm, ne, nm = sana.encode(pipe, prompts[i:i + batch], device, negative=null is None)
            for e in valid_tokens(pe, pm):
                if not torch.isfinite(e).all():
                    raise FloatingPointError(f"non-finite embedding among prompts {i} to {i + batch - 1}")
                f.write(e.contiguous().view(torch.int16).numpy().tobytes())
                offsets.append(offsets[-1] + len(e))
            null = valid_tokens(ne[:1], nm[:1])[0] if null is None else null
            if (i // batch) % 100 == 0:
                utils.log(f"{min(i + batch, len(prompts))}/{len(prompts)} prompts")
    np.save(os.path.join(out, "offsets.npy"), np.asarray(offsets, dtype=np.int64))
    np.save(os.path.join(out, "null.npy"), null.contiguous().view(torch.int16).numpy())
    with open(os.path.join(out, "prompts.json"), "w", encoding="utf-8") as f:
        json.dump(prompts, f, ensure_ascii=False)
    utils.save_json({"prompts": name, "n": len(prompts), "dim": pe.shape[-1], "length": pe.shape[1],
                     "revision": sana.REVISION}, os.path.join(out, "meta.json"))
    return np.diff(offsets)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompts", required=True, choices=["mjhq", "templates"])
    p.add_argument("--meta", default="data/mjhq/meta_data.json")
    p.add_argument("--ckpt", default="ckpt/sana-600m-512")
    p.add_argument("--batch", type=int, default=25)
    p.add_argument("--limit", type=int, default=0, help="only the first prompts (tests)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.prompts == "mjhq":
        with open(a.meta, "rb") as f:
            raw = f.read()
        if hashlib.sha256(raw).hexdigest() != META_SHA256:
            raise SystemExit(f"{a.meta} is not the meta_data.json of the pinned MJHQ-30K revision")
        prompts = [v["prompt"] for v in json.loads(raw).values()]
    else:
        prompts = sana.template_prompts()
    prompts = prompts[:a.limit or None]
    device = utils.pick_device(0)
    pipe = sana.load_pipeline(a.ckpt, device, parts=("text",))
    n = write_prompt_set(pipe, prompts, a.out, device, a.batch, a.prompts)
    utils.log(f"{len(prompts)} prompts, {n.mean():.1f} tokens on average, {n.max()} at most -> {a.out}")


if __name__ == "__main__":
    main()
