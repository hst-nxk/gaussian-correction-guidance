"""SANA-0.6B at 512 x 512 (Xie et al., 2025): text-to-image on DC-AE latents, d = 32 x 16 x 16 = 8192, with the settings of
the MJHQ-30K benchmark of the SANA and AREX papers.  Checkpoint: Efficient-Large-Model/Sana_600M_512px_diffusers at the
revision below; the pipeline is SanaPipeline of diffusers 0.35.2.

Field.  The network predicts noise minus data at timestep 1000 sigma, sigma = 1 - t = s / (1 + s), on the states
x = (1 - sigma) x1 + sigma x0 of the flow-matching coordinates of base.FlowModel, so v = -output and D = x - sigma output.
CFG acts on all latent channels (the pipeline's guidance_scale w is --cfg w --cfg-channels 0), one double batch in the
pipeline's order (empty prompt, prompt).  The pipeline gives its schedulers' truncated integer timesteps to the network,
the official AREX sampler gives 1000 sigma; `timesteps` holds the map in use (sampling.network_timesteps).

Prompts are the labels: a prompt set is a directory of scripts/sana_text.py, the label of a sample is the index of its
prompt and num_classes the number of prompts, so seed i gets prompt i mod num_classes.

Noise.  As in the official AREX scripts (github.com/glasgow233/AREX @ 1024112, scripts/sana): batches of 25, the batch that
starts at sample i0 drawn by one generator seeded with i0.  block_noise() reproduces it for any batch size.
"""
import contextlib
import json
import os
import shutil

import numpy as np
import torch

from .base import FlowModel

REPO = "Efficient-Large-Model/Sana_600M_512px_diffusers"
REVISION = "83d7a190bfd1fd070570a793d2dab5c7a3231b9d"
MAX_TOKENS = 300                    # max_sequence_length of the pipeline
NOISE_BLOCK = 25


def template_prompts(n=2000):
    """The synthetic prompts of the official AREX self-samples (scripts/sana/sana_selfsample.py)."""
    subj = ["a cat", "a mountain lake", "an old library", "a robot", "a bowl of fruit", "a city street",
            "a forest path", "a sailing boat", "a violin", "a desert dune", "a glass of water", "a red fox",
            "a cathedral", "a bicycle", "a plate of sushi", "a snowy village", "a lighthouse", "a hot air balloon",
            "a bookstore", "a waterfall"]
    style = ["photorealistic", "oil painting", "watercolor", "cinematic lighting", "macro photo", "pencil sketch",
             "3d render", "vintage photograph", "studio portrait", "golden hour"]
    extra = ["highly detailed", "soft focus", "dramatic shadows", "vivid colors", "minimalist", "misty",
             "wide angle", "close up", "warm tones", "cool tones"]
    rng = np.random.default_rng(0)
    return [f"{subj[rng.integers(len(subj))]}, {style[rng.integers(len(style))]}, {extra[rng.integers(len(extra))]}"
            for _ in range(n)]


def block_noise(seeds, shape, device, block=NOISE_BLOCK):
    """float32 noise (len(seeds), *shape): row i mod 25 of torch.randn(25, *shape) seeded with i - i mod 25, for seed i."""
    drawn, out = {}, []
    for i in seeds:
        i0 = int(i) - int(i) % block
        if i0 not in drawn:
            drawn[i0] = torch.randn(block, *shape, device=device, dtype=torch.float32,
                                    generator=torch.Generator(device).manual_seed(i0))
        out.append(drawn[i0][int(i) - i0])
    return torch.stack(out)


# ------------------------------------------------------------------------------------------------- text


def load_tokenizer(path):
    """GemmaTokenizerFast of the checkpoint.  Its tokenizer.json stores every merge as a pair, which tokenizers < 0.20
    (transformers < 4.45) cannot read; for them a copy with the merges as "a b" strings is written next to it, the older
    form of the same file.  No merge contains a blank, so the two forms are equivalent."""
    from transformers import GemmaTokenizerFast
    try:
        return GemmaTokenizerFast.from_pretrained(path)
    except Exception as e:                                   # tokenizers raises a plain Exception
        if "untagged enum" not in str(e):
            raise
    old = os.path.normpath(path) + "_string_merges"
    if not os.path.isfile(os.path.join(old, "tokenizer.json")):
        with open(os.path.join(path, "tokenizer.json"), encoding="utf-8") as f:
            tok = json.load(f)
        merges = tok["model"]["merges"]
        if any(len(m) != 2 or " " in m[0] or " " in m[1] for m in merges):
            raise ValueError(f"{path}: merges that have no string form")
        tok["model"]["merges"] = [" ".join(m) for m in merges]
        os.makedirs(old, exist_ok=True)
        for f in ("special_tokens_map.json", "tokenizer_config.json", "tokenizer.model"):
            shutil.copyfile(os.path.join(path, f), os.path.join(old, f))
        tmp = os.path.join(old, "tokenizer.json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(tok, f, ensure_ascii=False)
        os.replace(tmp, os.path.join(old, "tokenizer.json"))
    return GemmaTokenizerFast.from_pretrained(old)


def load_pipeline(path, device, dtype=torch.bfloat16, parts=("text", "transformer", "vae")):
    """SanaPipeline from the checkpoint directory, component by component: from_pretrained as a whole would stop at the
    tokenizer (load_tokenizer).  Components that are not in `parts` are None.  sdpa is what from_pretrained chooses for
    Gemma 2 by default (checked in transformers 4.44.2 and 4.57.6); it is named because the eager attention differs: it
    also applies the soft cap of the attention logits."""
    from diffusers import AutoencoderDC, DPMSolverMultistepScheduler, SanaPipeline, SanaTransformer2DModel
    sub = lambda name: os.path.join(path, name)              # noqa: E731
    text = tok = net = vae = None
    if "text" in parts:
        from transformers import Gemma2Model
        tok = load_tokenizer(sub("tokenizer"))
        text = Gemma2Model.from_pretrained(sub("text_encoder"), torch_dtype=dtype, attn_implementation="sdpa")
        text = text.to(device).eval().requires_grad_(False)
    if "transformer" in parts:
        net = SanaTransformer2DModel.from_pretrained(sub("transformer"), torch_dtype=dtype)
        net = net.to(device).eval().requires_grad_(False)
    if "vae" in parts:
        vae = AutoencoderDC.from_pretrained(sub("vae"), torch_dtype=dtype).to(device).eval().requires_grad_(False)
    pipe = SanaPipeline(tokenizer=tok, text_encoder=text, vae=vae, transformer=net,
                        scheduler=DPMSolverMultistepScheduler.from_pretrained(sub("scheduler")))
    pipe.set_progress_bar_config(disable=True)
    return pipe


def encode(pipe, prompts, device, negative=True):
    """encode_prompt as the official AREX scripts call it: (prompt embeddings, mask, negative embeddings, negative
    mask), with the pipeline's own instruction in front of the prompts and the empty negative prompt.  The pipeline
    encodes the two in separate calls of the text encoder; negative=False leaves out the second (None, None)."""
    import inspect
    chi = inspect.signature(type(pipe).__call__).parameters["complex_human_instruction"].default
    with torch.no_grad():
        return pipe.encode_prompt(list(prompts), do_classifier_free_guidance=negative, device=device,
                                  clean_caption=False, max_sequence_length=MAX_TOKENS, complex_human_instruction=chi)


class PromptSet:
    """Text embeddings of a prompt set, written by scripts/sana_text.py: the embeddings of the valid tokens of every
    prompt in one memory-mapped file (bf16 stored as int16), their offsets, and the empty prompt.  batch() returns what
    encode() returns for these prompts, in the order (negative, positive), with zeros at the masked positions instead
    of the text encoder's outputs at the padding.  The transformer adds -10000 to the attention logits of masked
    positions, so their content has no influence."""

    def __init__(self, path):
        with open(os.path.join(path, "meta.json"), encoding="utf-8") as f:
            self.meta = json.load(f)
        self.path, self.n, self.dim, self.length = path, self.meta["n"], self.meta["dim"], self.meta["length"]
        self.offsets = np.load(os.path.join(path, "offsets.npy"))
        self.tokens = np.memmap(os.path.join(path, "tokens.bin"), dtype=np.int16, mode="r").reshape(-1, self.dim)
        if len(self.offsets) != self.n + 1 or self.offsets[-1] != len(self.tokens):
            raise ValueError(f"{path}: incomplete embeddings, run scripts/sana_text.py again")
        self.null = torch.from_numpy(np.load(os.path.join(path, "null.npy"))).view(torch.bfloat16)

    @property
    def prompts(self):
        with open(os.path.join(self.path, "prompts.json"), encoding="utf-8") as f:
            return json.load(f)

    def valid(self, i):
        """(n_i, dim) embeddings of the valid tokens of prompt i, in bf16."""
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        return torch.from_numpy(np.array(self.tokens[a:b])).view(torch.bfloat16)

    def batch(self, labels, device):
        rows = [self.null] * len(labels) + [self.valid(int(i)) for i in labels]
        emb = torch.zeros(len(rows), self.length, self.dim, dtype=torch.bfloat16)
        mask = torch.zeros(len(rows), self.length, dtype=torch.int64)
        for j, e in enumerate(rows):
            emb[j, :len(e)] = e
            mask[j, :len(e)] = 1
        return emb.to(device), mask.to(device)


# ------------------------------------------------------------------------------------------------- model


class SanaModel(FlowModel):
    supports_cfg = True
    default_grid = "flow_shift"
    grid_defaults = {"shift": 3.0, "t_min": 1e-3, "s_min": 1e-3, "s_max": 999.0, "rho": 7.0}
    integer_timesteps = True         # the released pipeline truncates them (sampling.network_timesteps)

    def __init__(self, path, prompts, device="cuda", precision="bf16", name="sana-600m-512", pipe=None, decode_chunk=10):
        """path: checkpoint directory (download_checkpoints.sh sana).  prompts: directory of scripts/sana_text.py.
        pipe: a loaded pipeline to use instead of the checkpoint."""
        super().__init__(device)
        self.name, self.decode_chunk = name, decode_chunk
        self.dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[precision]
        pipe = pipe or load_pipeline(path, self.device, self.dtype, parts=("transformer", "vae"))
        self.net, self.vae = pipe.transformer, pipe.vae
        size = self.net.config.sample_size
        self.shape = (self.net.config.in_channels, size, size)                      # (32, 16, 16)
        self.text = PromptSet(prompts)
        self.num_classes = self.text.n
        self.timesteps = None
        self._batch = (None, None, None)

    def noise(self, seeds, rnd=None):
        return block_noise(seeds, self.shape, self.device)

    @contextlib.contextmanager
    def network_dtype(self, dtype):
        """The transformer in another precision (the official alpha calibration casts the bf16 weights to fp32)."""
        before = self.net.dtype
        self.net.to(dtype)
        try:
            yield
        finally:
            self.net.to(before)

    def _timestep(self, s):
        if self.timesteps is None:
            return 1000.0 * s / (1.0 + s)
        return float(self.timesteps[s])                      # KeyError: a level that is not on the scheduler's grid

    def _text(self, labels):
        key = tuple(torch.as_tensor(labels).tolist())
        if self._batch[0] != key:                            # one batch of samples uses the same prompts at every step
            self._batch = (None, None, None)
            self._batch = (key, *self.text.batch(key, self.device))
        return self._batch[1:]

    @torch.no_grad()
    def _output(self, x, s, emb, mask):
        """Network output (noise minus data) in float64 for (n, d) states x at noise level s."""
        n = x.shape[0]
        o = self.net(x.reshape(n, *self.shape).to(torch.float32).to(self.net.dtype),
                     encoder_hidden_states=emb.to(self.net.dtype), encoder_attention_mask=mask,
                     timestep=torch.full((n,), self._timestep(float(s)), device=self.device, dtype=torch.float32),
                     return_dict=False)[0]
        self.rows += n
        return o.float().reshape(n, -1).to(torch.float64)

    def denoise(self, y, s, labels=None, uncond=False, perturb=False):
        t = 1.0 / (1.0 + float(s))
        x = t * y
        emb, mask = self._text(labels)
        half = slice(0, len(y)) if uncond else slice(len(y), None)
        return x - (1.0 - t) * self._output(x, s, emb[half], mask[half]).to(y.dtype)

    def denoise_cfg(self, y, s, labels):
        """(D_cond, D_uncond) from one double batch, the pipeline's cat([negative, positive])."""
        t = 1.0 / (1.0 + float(s))
        x = t * y
        ou, oc = self._output(torch.cat([x, x]), s, *self._text(labels)).to(y.dtype).chunk(2)
        return x - (1.0 - t) * oc, x - (1.0 - t) * ou

    @torch.no_grad()
    def decode(self, y):
        """Latents -> uint8 images (B, 3, 512, 512) as in the official AREX script; the pipeline does the same with the
        last scaling in bf16 (at most one grey level apart).  The chunk only bounds the memory of the decoder."""
        out = []
        for z in y.split(self.decode_chunk):
            z = z.reshape(-1, *self.shape).to(torch.float32).to(self.vae.dtype)
            img = self.vae.decode(z / self.vae.config.scaling_factor, return_dict=False)[0]
            out.append(((img.float() / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8))
        return torch.cat(out)
