"""SANA (gcgg/models/sana.py, scripts/sana_*.py) against the code it reproduces: pipeline and schedulers of diffusers
0.35.2, the official AREX scripts for SANA (github.com/glasgow233/AREX @ 1024112) and the FID toolkit of SANA
(github.com/NVlabs/Sana @ e32b520), both fetched by setup_third_party.sh.

The official scripts are executed as they are, on the CPU with a tiny random SANA model in place of the checkpoint (local()
changes the device and, where stated, the latent shape), and their latents, moments, alpha, profile and FID are compared with
ours.  States are float32 in the official code and float64 in ours, so agreement is up to float32 rounding."""
import argparse
import ast
import glob
import json
import os
import re
import sys
import types
import zipfile

import numpy as np
import pytest
import torch

pytest.importorskip("diffusers")
pytest.importorskip("transformers")
pytest.importorskip("torchvision")
import diffusers  # noqa: E402
from diffusers import (AutoencoderDC, DPMSolverMultistepScheduler, SanaPipeline,  # noqa: E402
                       SanaTransformer2DModel, UniPCMultistepScheduler)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import fit_gaussian  # noqa: E402
import sana_check  # noqa: E402
import sana_profile  # noqa: E402
import sana_refs  # noqa: E402
import sana_text  # noqa: E402
from gcgg import gaussian, metrics, schedules, solvers  # noqa: E402
from gcgg.guidance import Guided, Term  # noqa: E402
from gcgg.models import sana  # noqa: E402
from gcgg.sampling import Method, Sampler  # noqa: E402
from helpers import random_mixture  # noqa: E402
from test_official import repo_file  # noqa: E402

# scheduler/scheduler_config.json of the checkpoint: the entries that differ from the defaults of the class
FACTORY = {"algorithm_type": "dpmsolver++", "solver_order": 2, "solver_type": "midpoint", "lower_order_final": True,
           "prediction_type": "flow_prediction", "use_flow_sigmas": True, "flow_shift": 3.0, "final_sigmas_type": "zero"}
CFG = [Term("cfg", 3.5)]                                     # w = 4.5
SOLVERS = {"dpmpp2m": DPMSolverMultistepScheduler, "unipc": UniPCMultistepScheduler}


@pytest.fixture(autouse=True)
def float32_default():
    """The official code relies on torch's default dtype."""
    torch.set_default_dtype(torch.float32)
    yield
    torch.set_default_dtype(torch.float64)


def scheduler(solver):
    return SOLVERS[solver].from_config(DPMSolverMultistepScheduler(**FACTORY).config)


def rel(a, b):
    a, b = a.to(torch.float64).reshape(-1), b.to(torch.float64).reshape(-1)
    return float((a - b).norm() / b.norm())


# --------------------------------------------------------------------------------------------- the schedulers


@pytest.mark.parametrize("solver", SOLVERS)
def test_grid_and_timesteps_are_the_schedulers(solver):
    sch = scheduler(solver)
    for N in range(1, 51):
        sch.set_timesteps(N)
        sig, t = schedules.flow_shift_sigmas(N)
        assert np.array_equal(sig, sch.sigmas[:-1].numpy()) and float(sch.sigmas[-1]) == 0.0
        assert np.array_equal(t, sch.timesteps.numpy())
        s = schedules.make("flow_shift", N)
        assert len(s) == N + 1 and s[-1] == 0.0
        assert np.allclose([v / (1 + v) for v in s[:-1]], sig.astype(np.float64), rtol=1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("N", [1, 2, 3, 4, 5, 7, 10, 20])
def test_solvers_are_the_schedulers(solver, N):
    """The pipeline's loop with diffusers' scheduler against ours at order 2 (UniPC: bh2), on an exact mixture field."""
    gmm = random_mixture(d=4, seed=5)
    sch = scheduler(solver)
    sch.set_timesteps(N)
    x0 = torch.randn(6, 4, generator=torch.Generator().manual_seed(1))
    x = x0
    for i, t in enumerate(sch.timesteps):
        sg = float(sch.sigmas[i])
        D = gmm.denoise(x.double() / (1 - sg), sg / (1 - sg))
        x = sch.step(((x.double() - D) / sg).float(), t, x, return_dict=False)[0]
    sig = schedules.make("flow_shift", N)
    ours = solvers.run(solver, gmm.denoise, x0.double() * (1 + sig[0]), sig, order=2,
                       **({"variant": "bh2"} if solver == "unipc" else {}))
    assert rel(ours, x) < 2e-5


# --------------------------------------------------------------------------------------------- a tiny SANA


def tiny_pipeline(texts, shape, blocks):
    """SanaPipeline with random weights: the classes of the checkpoint, one word per token."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import Gemma2Config, Gemma2Model, PreTrainedTokenizerFast
    import inspect
    chi = inspect.signature(SanaPipeline.__call__).parameters["complex_human_instruction"].default
    words = sorted({w for t in [*texts, *(v.lower() for v in texts), *chi] for w in re.findall(r"\w+|[^\w\s]+", t)})
    vocab = {w: i for i, w in enumerate(["<pad>", "<bos>", "<unk>", *words])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(single="<bos> $A", special_tokens=[("<bos>", 1)])
    tok = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", bos_token="<bos>", unk_token="<unk>")
    torch.manual_seed(0)
    text = Gemma2Model(Gemma2Config(vocab_size=len(vocab), hidden_size=24, intermediate_size=32, num_hidden_layers=2,
                                    num_attention_heads=2, num_key_value_heads=1, head_dim=8, query_pre_attn_scalar=8,
                                    max_position_embeddings=2048, attn_implementation="eager"))
    net = SanaTransformer2DModel(in_channels=shape[0], out_channels=shape[0], num_attention_heads=2, attention_head_dim=8,
                                 num_layers=2, num_cross_attention_heads=2, cross_attention_head_dim=8,
                                 cross_attention_dim=16, caption_channels=24, mlp_ratio=2.0, sample_size=shape[1])
    ch = (8,) * blocks
    vae = AutoencoderDC(latent_channels=shape[0], encoder_block_out_channels=ch, decoder_block_out_channels=ch,
                        encoder_layers_per_block=(1,) * blocks, decoder_layers_per_block=(1,) * blocks,
                        encoder_qkv_multiscales=((),) * blocks, decoder_qkv_multiscales=((),) * blocks,
                        encoder_out_shortcut=False, decoder_in_shortcut=False, scaling_factor=0.41407)
    pipe = SanaPipeline(tokenizer=tok, text_encoder=text.to(torch.bfloat16).eval(), vae=vae.eval(), transformer=net.eval(),
                        scheduler=DPMSolverMultistepScheduler(**FACTORY))
    pipe.set_progress_bar_config(disable=True)
    for m in (pipe.text_encoder, pipe.vae, pipe.transformer):
        m.requires_grad_(False)
    return pipe


PROMPTS = [f"{a} {b}, {c}" for a in ("A cat", "two dogs", "An old boat") for b in ("in the rain", "on a hill", "at night")
           for c in ("oil painting", "photo", "sketch", "35mm film", "very detailed, sharp focus", "pastel")]   # 54


def with_text(pipe, prompts, path):
    """Our model on the pipeline's networks, with the embeddings of `prompts` written by scripts/sana_text.py."""
    sana_text.write_prompt_set(pipe, prompts, str(path), "cpu")
    return sana.SanaModel(None, str(path), "cpu", pipe=pipe)


@pytest.mark.parametrize("solver,N", [("dpmpp2m", 4), ("dpmpp2m", 9), ("unipc", 5)])
def test_sampler_is_the_pipeline(tmp_path, solver, N):
    """Prompts in, latents out: SanaPipeline.__call__ with its default arguments against sampling.Sampler, from the text
    encoder to the last solver step.  Only the scheduler is exchanged for UniPC."""
    pipe = tiny_pipeline(PROMPTS, (32, 16, 16), 6)
    pipe.scheduler = scheduler(solver)
    ref = pipe(PROMPTS[25:50], num_inference_steps=N, guidance_scale=4.5, output_type="latent",
               generator=torch.Generator().manual_seed(25)).images
    model = with_text(pipe, PROMPTS, tmp_path / "text")
    assert model.shape == (32, 16, 16) and model.num_classes == len(PROMPTS)
    m = Method(solver=solver, order=2, nfe=N, terms=CFG)
    y, labels, nfe = Sampler(model, m).sample(list(range(25, 50)))
    assert nfe == N and model.rows == 2 * 25 * N and labels.tolist() == list(range(25, 50))
    assert rel(y, ref) < 2e-5
    part, _, _ = Sampler(model, m).sample([30, 31, 49])      # the samples do not depend on the batch
    assert rel(part, ref[[5, 6, 24]]) < 2e-5
    other, _, _ = Sampler(model, Method(solver=solver, order=2, nfe=N, terms=CFG, timesteps="float")).sample([30, 31, 49])
    assert rel(other, ref[[5, 6, 24]]) > 1e-4                # the truncation of the timesteps matters


def test_the_check_on_the_released_weights(tmp_path):
    """scripts/sana_check.py: agreement on a pipeline of random weights, and none once an embedding or the timesteps differ."""
    pipe = tiny_pipeline(PROMPTS, (32, 16, 16), 6)
    model = with_text(pipe, PROMPTS, tmp_path / "text")
    assert sana_check.check_text(pipe, model.text, "cpu") == 0.0
    for solver in SOLVERS:
        lat, img = sana_check.check_sampler(pipe, model, solver, 4)
        assert lat < 2e-5 and img <= 1
    model.integer_timesteps = False
    assert sana_check.check_sampler(pipe, model, "dpmpp2m", 4)[0] > 1e-4
    other = sana.PromptSet(str(tmp_path / "text"))
    other.offsets = other.offsets.copy()
    other.offsets[3] += 1                                    # one token of prompt 3 counted with prompt 2
    assert sana_check.check_text(pipe, other, "cpu") > sana_check.TEXT_TOL


# --------------------------------------------------------------------------------------------- the official AREX scripts


class local(ast.NodeTransformer):
    """The changes of an official script for these tests: "cuda" -> "cpu", and 32, 16, 16 -> shape."""

    def __init__(self, shape):
        self.shape = shape

    def visit_Constant(self, node):
        return ast.copy_location(ast.Constant("cpu"), node) if node.value == "cuda" else node

    def visit_Call(self, node):
        self.generic_visit(node)
        for i in range(len(node.args) - 2):
            part = node.args[i:i + 3]
            if [getattr(v, "value", None) for v in part] == [32, 16, 16]:
                for v, c in zip(part, self.shape):
                    v.value = c
        return node


def run_official(monkeypatch, root, name, argv, pipe):
    """Execute AREX/scripts/sana/<name> with `root` as its repository directory; returns its namespace."""
    shape = (pipe.transformer.config.in_channels,) + (pipe.transformer.config.sample_size,) * 2

    def execute(ns, *parts):
        path = repo_file("AREX", *parts)
        with open(path, encoding="utf-8") as f:
            tree = local(shape).visit(ast.parse(f.read(), path))
        exec(compile(tree, path, "exec"), ns)

    monkeypatch.setattr(sys, "argv", [name, *argv])
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(diffusers.SanaPipeline, "from_pretrained", classmethod(lambda cls, *a, **k: pipe))
    common = types.ModuleType("arex.common")                 # the constants of arex/common.py; its data loader is not used
    common.DEV, common.TMIN, common.load_cifar = "cpu", 1e-3, None
    surrogate = types.ModuleType("arex.surrogate")
    for key, mod in (("arex", types.ModuleType("arex")), ("arex.common", common), ("arex.surrogate", surrogate)):
        monkeypatch.setitem(sys.modules, key, mod)
    execute(surrogate.__dict__, "arex", "surrogate.py")
    ns = {"__name__": "__main__", "__file__": os.path.join(str(root), "scripts", "sana", name)}
    execute(ns, "scripts", "sana", name)
    return ns


def test_self_samples_are_the_official_ones(tmp_path, monkeypatch):
    """sana_selfsample.py: prompts, noise and endpoint latents of the first 50 self-samples."""
    pipe = tiny_pipeline(sana.template_prompts(), (32, 16, 16), 6)
    ns = run_official(monkeypatch, tmp_path, "sana_selfsample.py", ["--n", "50", "--steps", "3"], pipe)
    assert ns["prompts"] == sana.template_prompts()
    z = torch.cat([torch.load(f, weights_only=True) for f in sorted(glob.glob(str(tmp_path / "runs/sana512_latents/z_*.pt")))])
    model = with_text(pipe, ns["prompts"][:50], tmp_path / "text")
    y, _, _ = Sampler(model, Method(solver="dpmpp2m", nfe=3, terms=CFG)).sample(list(range(900000, 900050)))
    assert z.shape == (50, 32, 16, 16) and rel(y, z) < 2e-5


@pytest.fixture()
def calibrated(tmp_path, monkeypatch):
    """sana_moments.py on 200 latents of 40 prompts, d = 64, and the Gaussian model of scripts/fit_gaussian.py."""
    pipe = tiny_pipeline(PROMPTS, (4, 4, 4), 4)
    P, prompts = 40, PROMPTS[:40]
    g = torch.Generator().manual_seed(3)
    A = torch.randn(64, 64, generator=g) * torch.logspace(-1, 0.3, 64)
    means = torch.randn(P, 64, generator=g)
    z = (means.repeat(5, 1) + torch.randn(5 * P, 64, generator=g) @ A.T / 8).reshape(-1, 4, 4, 4)
    out = tmp_path / "runs" / "sana512_latents"
    out.mkdir(parents=True)
    for k in range(2):
        torch.save(z[100 * k:100 * (k + 1)].clone(), out / f"z_{k:04d}.pt")
    (out / "prompts.json").write_text(json.dumps(prompts))
    ns = run_official(monkeypatch, tmp_path, "sana_moments.py",
                      ["--prompts", "40", "--bs", "8", "--alpha_prompts", "10:34"], pipe)
    torch.save({"x": z.flatten(1), "labels": torch.arange(200) % P, "shape": (4, 4, 4), "num_classes": P},
               tmp_path / "self.pt")
    monkeypatch.setattr(sys, "argv", ["fit_gaussian.py", "--latents", str(tmp_path / "self.pt"), "--no-dct", "--out",
                                      str(tmp_path / "stats.pt")])
    fit_gaussian.main()
    G = gaussian.build(gaussian.load_stats(str(tmp_path / "stats.pt")), kind="full", cond=True)
    return pipe, prompts, G, ns


def test_moments_and_alpha_are_the_official_ones(tmp_path, calibrated):
    pipe, prompts, G, ns = calibrated
    st = torch.load(tmp_path / "runs/sana512_latents/sbar_N200.pt", weights_only=True)
    assert rel(G.mean, st["m1"]) < 1e-6
    order = torch.argsort(st["lam"], descending=True)
    assert rel(G.lam, st["lam"][order]) < 1e-6
    basis = G.inv(torch.eye(64, dtype=torch.float64))
    assert rel(basis.T @ torch.diag(G.lam) @ basis, st["U"] @ torch.diag(st["lam"]) @ st["U"].T) < 1e-5
    model = with_text(pipe, prompts, tmp_path / "text")
    t0 = 1 / (1 + schedules.make("flow_shift", 20)[0])
    alpha, lo, hi = sana_profile.fit_alpha(lambda lab: Guided(model, lab, CFG), G.class_means, G.mean.double(),
                                           list(range(10, 34)), t0, model.shape, "cpu", batch=8)
    ref = json.loads((tmp_path / "runs/sana512_latents/alpha.json").read_text())
    assert t0 == pytest.approx(ref["t0"], rel=1e-6)
    assert alpha == pytest.approx(ref["alpha"], rel=1e-4, abs=1e-6) and min(lo, hi) < alpha < max(lo, hi)


@pytest.mark.parametrize("scheme,rho", [("frozen", 0.5), ("ab2", 0.35), ("ab3", 0.2)])
def test_arex_is_the_official_sampler(tmp_path, monkeypatch, calibrated, scheme, rho):
    """arex_sana.py from its calibration files to the JPEG files: profile, latents and images."""
    pipe, prompts, G, _ = calibrated
    mj = tmp_path / "data/test/PG-eval-data/MJHQ-30K"
    mj.mkdir(parents=True)
    (mj / "meta_data.json").write_text(json.dumps({f"k{i}": {"category": "c", "prompt": p}
                                                   for i, p in enumerate(PROMPTS[:50])}))
    seen, decode = [], pipe.vae.decode
    monkeypatch.setattr(pipe.vae, "decode", lambda z, **k: (seen.append(z.clone()), decode(z, **k))[1])
    ns = run_official(monkeypatch, tmp_path, "arex_sana.py",
                      ["--n", "50", "--nfes", "4,7", "--scheme", scheme, "--rho", str(rho), "--phi", "--phi_prompts", "8:40",
                       "--sbar_file", "runs/sana512_latents/sbar_N200.pt", "--alpha_file",
                       "runs/sana512_latents/alpha.json", "--no_fid", "--keep"], pipe)
    monkeypatch.setattr(pipe.vae, "decode", decode)
    ref = torch.cat(seen).reshape(2, 50, -1) * pipe.vae.config.scaling_factor

    model = with_text(pipe, prompts, tmp_path / "text")
    u, phi = sana_profile.measure_phi(lambda lab: Guided(model, lab, CFG), G, G.mean.double(), ns["ALPHA"],
                                      list(range(8, 40)), model.shape, "cpu", batch=25)
    assert torch.equal(u, ns["UG"])                          # the eigenvectors are unique up to order and sign
    assert rel(phi, ns["PHI"][:, torch.argsort(ns["sur"].lam, descending=True)]) < 1e-4

    model = with_text(pipe, PROMPTS[:50], tmp_path / "text50")
    for k, N in enumerate((4, 7)):
        m = Method(solver="arex", arex_scheme="one" if scheme == "frozen" else scheme, arex_rho=rho, arex_center="alpha",
                   center="alpha", nfe=N, terms=CFG)
        y, _, nfe = Sampler(model, m, G, profile={"u": u, "phi": phi}, alpha=ns["ALPHA"]).sample(list(range(50)))
        assert nfe == N and rel(y, ref[k]) < 1e-4
        from PIL import Image
        files = sorted(glob.glob(str(tmp_path / f"runs/sana_bench/imgs/*_nfe{N}/*.jpg")), key=lambda f: int(
            re.search(r"k(\d+)\.jpg", f).group(1)))
        assert len(files) == 50
        for f, img in zip(files, model.decode(ref[k])):      # rounding and JPEG quality
            assert np.array_equal(np.asarray(Image.open(f)), metrics.jpeg_round_trip(img.permute(1, 2, 0).numpy()))


# --------------------------------------------------------------------------------------------- GC with AREX-C's center


@pytest.mark.parametrize("solver", ["dpmpp2m", "unipc", "ddim", "deis", "ipndm", "heun"])
def test_center_of_the_first_evaluation(tmp_path, calibrated, solver):
    """--center alpha equals GC with the fixed center m1 + alpha (D(y_0, s_0) - m1) and costs no evaluation."""
    pipe, prompts, G, _ = calibrated
    model = with_text(pipe, prompts, tmp_path / "text")
    seeds, a = list(range(12)), 0.3
    m = Method(solver=solver, gc=True, gc_rank=0.3, center="alpha", nfe=5, timesteps="float", terms=CFG)
    sampler = Sampler(model, m, G, alpha=a)
    y, _, nfe = sampler.sample(seeds)
    den, sig = Guided(model, torch.arange(12), CFG), sampler.sig
    y0 = (1 + sig[0]) * model.noise(seeds).reshape(12, -1).double()
    c = G.mean.double() + a * (den(y0, sig[0]) - G.mean.double())
    kw = {"heun": {"flow": True}, "deis": {"time": "flow"}}.get(solver, {})
    ref = solvers.run(solver, Guided(model, torch.arange(12), CFG), y0, sig, gc=solvers.GC(G, c, rank=0.3), **kw)
    base, _, nfe0 = Sampler(model, Method(solver=solver, nfe=5, timesteps="float", terms=CFG)).sample(seeds)
    assert torch.allclose(y, ref, rtol=0, atol=1e-10) and nfe == nfe0 and rel(y, base) > 1e-3


def test_center_alpha_only_where_it_is_defined(tmp_path, calibrated):
    pipe, prompts, G, _ = calibrated
    model = with_text(pipe, prompts, tmp_path / "text")
    for bad in (dict(gc=True), dict(gc=True, prior="gauss", alpha=0.3), dict(gc=True, terms=[Term("gg", 0.1)], alpha=0.3),
                dict(solver="arex", alpha=0.3), dict(solver="arex", arex_center="alpha", timesteps="int", alpha=0.3)):
        bad = dict(bad)
        alpha = bad.pop("alpha", None)
        with pytest.raises(ValueError):
            Sampler(model, Method(center="alpha", nfe=4, **bad), G, alpha=alpha)


# --------------------------------------------------------------------------------------------- the FID toolkit


def test_fid_is_the_toolkits(tmp_path, monkeypatch):
    """compute_fid.py on files (reference images of several sizes, generated JPEG files) against scripts/sana_refs.py,
    metrics.ToolkitInceptionDetector and metrics.frechet_distance; Inception has random weights here."""
    from PIL import Image
    from torchvision.models import inception as tv
    folder = ("Sana", "tools", "metrics", "pytorch-fid")
    n, rng = 24, np.random.default_rng(0)
    img = tmp_path / "PG-eval-data" / "imgs"
    gen = tmp_path / "gen" / "run"
    gen.mkdir(parents=True)
    meta, fake = {}, []
    with zipfile.ZipFile(tmp_path / "imgs.zip", "w") as z:
        for i in range(n):                                   # keys in the order of the toolkit's sorted file list
            key, cat = f"{i:03d}", "ab"[i >= n // 2]
            h, w = [(600, 800), (1024, 1024), (640, 530)][i % 3]
            a = rng.integers(0, 256, (h // 40, w // 40, 3), dtype=np.uint8)
            (img / cat).mkdir(parents=True, exist_ok=True)
            Image.fromarray(a).resize((w, h), Image.BICUBIC).save(img / cat / f"{key}.jpg")
            z.write(img / cat / f"{key}.jpg", f"{cat}/{key}.jpg")
            meta[key] = {"category": cat, "prompt": key}
            b = Image.fromarray(rng.integers(0, 256, (9, 9, 3), dtype=np.uint8)).resize((512, 512), Image.BICUBIC)
            b.save(gen / f"{key}.jpg", quality=95)
            fake.append(np.asarray(b))
    (tmp_path / "meta.json").write_text(json.dumps(meta))

    torch.manual_seed(1)
    net = tv.Inception3(num_classes=1008, aux_logits=False, init_weights=False)
    net.Mixed_5b, net.Mixed_5c, net.Mixed_5d = tv.InceptionA(192, 32), tv.InceptionA(256, 64), tv.InceptionA(288, 64)
    weights = tmp_path / "output" / "pretrained_models" / metrics.PT_INCEPTION
    weights.parent.mkdir(parents=True)
    torch.save(net.state_dict(), weights)

    monkeypatch.chdir(tmp_path)                              # the toolkit loads the weights from a relative path
    mods = {k: types.ModuleType(k) for k in ("pytorch_fid", "pytorch_fid.inception", "tools", "tools.metrics",
                                             "tools.metrics.utils", "toolkit_fid")}
    mods["tools.metrics.utils"].tracker = None               # an online logger
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    for k, parts in (("pytorch_fid.inception", ("src", "pytorch_fid", "inception.py")), ("toolkit_fid", ("compute_fid.py",))):
        path = repo_file(*folder, *parts)
        with open(path, encoding="utf-8") as f:
            exec(compile(f.read(), path, "exec"), mods[k].__dict__)
    kit = mods["toolkit_fid"]
    kit.sample_nums = n
    kit.args = argparse.Namespace(img_size=512, exp_name="run", gpu_id=0, img_path=str(img))
    kit.save_fid_stats(["meta.json", "ref.npz"], 50, "cpu", 2048, 0)
    kit.args.img_path = str(tmp_path / "gen")
    ref = kit.calculate_fid_given_paths(["ref.npz", "meta.json"], 50, "cpu", 2048, 0)

    det = metrics.ToolkitInceptionDetector(str(weights), "cpu")
    ds = sana_refs.MJHQImages("meta.json", "imgs.zip")
    stats = []
    for f in (det.image_features(torch.stack([ds[i] for i in range(n)])),
              det.features(torch.from_numpy(np.stack(fake)).permute(0, 3, 1, 2))):
        acc = metrics.StatsAccumulator(2048, "cpu")
        acc.add(f)
        stats += metrics.mu_sigma(acc.n, acc.s1, acc.s2)
    with np.load("ref.npz") as f:
        assert np.allclose(stats[0], f["mu"], rtol=1e-5) and np.allclose(stats[1], f["sigma"], rtol=1e-3, atol=1e-7)
    assert metrics.frechet_distance(stats[2], stats[3], stats[0], stats[1]) == pytest.approx(ref, rel=1e-4)


# --------------------------------------------------------------------------------------------- the real tokenizer


def test_tokenizer_with_string_merges():
    """The rewritten tokenizer.json against the checkpoint's sentencepiece model (needs download_checkpoints.sh sana)."""
    spm = pytest.importorskip("sentencepiece")
    path = os.path.join(os.environ.get("GCGG_SANA", os.path.join(ROOT, "ckpt", "sana-600m-512")), "tokenizer")
    if not os.path.isfile(os.path.join(path, "tokenizer.model")):
        pytest.skip(f"{path}: no tokenizer")
    tok, sp = sana.load_tokenizer(path), spm.SentencePieceProcessor(model_file=os.path.join(path, "tokenizer.model"))
    for p in [*sana.template_prompts()[:200], "Façade — 35mm, f/1.8; \"été\"  two  spaces 東京 ❤"]:
        assert tok(p).input_ids == [sp.bos_id(), *sp.encode(p)]
