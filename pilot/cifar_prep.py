"""CIFAR-10 preparation for the GC / GG experiments (CPU only, no GPU).

  1. decodes the HuggingFace parquet files (uoft-cs/cifar10) into uint8 arrays  -> data/cifar10/cifar_u8.npz
  2. fits the Gaussian weak model in the sampler's space (x in [-1, 1], NCHW, d = 3072):
       full covariance          : mu, eigenvalues lam, eigenvectors U          (2 d^2 per denoiser call)
       per-frequency colour 3x3 : 2-D DCT per channel, one 3x3 colour covariance per frequency (O(d C))
     -> data/cifar10/gauss.pt

  python -I cifar_prep.py
"""
import io, math, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "cifar10")


def decode(split):
    import pyarrow.parquet as pq
    from PIL import Image
    t = pq.read_table(os.path.join(DATA, "plain_text", f"{split}-00000-of-00001.parquet")).to_pydict()
    X = np.stack([np.asarray(Image.open(io.BytesIO(d["bytes"])).convert("RGB")) for d in t["img"]])
    return X, np.asarray(t["label"], dtype=np.int64)


def dct_matrix(n):
    k = torch.arange(n, dtype=torch.float64)[:, None]; i = torch.arange(n, dtype=torch.float64)[None]
    D = torch.cos(math.pi * (2 * i + 1) * k / (2 * n)) * math.sqrt(2 / n); D[0] /= math.sqrt(2)
    return D


def main():
    t0 = time.time()
    Xtr, ytr = decode("train"); Xte, yte = decode("test")
    print("decoded", Xtr.shape, Xte.shape, f"{time.time() - t0:.1f}s", flush=True)
    np.savez(os.path.join(DATA, "cifar_u8.npz"), train=Xtr, train_y=ytr, test=Xte, test_y=yte)

    X = torch.from_numpy(Xtr).permute(0, 3, 1, 2).double() / 127.5 - 1          # (N, 3, 32, 32) in [-1, 1]
    mu = X.mean(0); F = (X - mu).flatten(1)
    C = torch.zeros(F.shape[1], F.shape[1], dtype=torch.float64)
    for b in range(0, len(F), 5000): C += F[b:b + 5000].T @ F[b:b + 5000]
    C /= len(F)
    lam, U = torch.linalg.eigh(C); lam = lam.clamp_min(0)
    print(f"eigh done {time.time() - t0:.1f}s; total var {lam.sum():.2f}; top-5 {lam.flip(0)[:5].numpy().round(2)}; "
          f"#eig>1e-3: {(lam > 1e-3).sum().item()}", flush=True)

    D = dct_matrix(32)
    Y = D @ (X - mu) @ D.T                                                       # per-channel 2-D DCT, (N, 3, 32, 32)
    Yf = Y.permute(2, 3, 0, 1)                                                   # (32, 32, N, 3)
    S = torch.einsum("uvnc,uvnd->uvcd", Yf, Yf) / len(X)                         # (32, 32, 3, 3) colour covariance per frequency
    e, V = torch.linalg.eigh(S); e = e.clamp_min(0)
    print(f"dct blocks done {time.time() - t0:.1f}s; dct total var {e.sum():.2f} (full {lam.sum():.2f})", flush=True)

    torch.save({"mu": mu.float(), "lam": lam.float(), "U": U.float(), "dct": D.float(), "dct_e": e.float(), "dct_V": V.float()},
               os.path.join(DATA, "gauss.pt"))
    print("saved", os.path.join(DATA, "gauss.pt"), f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
