"""Train the conditional DCGAN that generates synthetic thermal rack frames.

    python train_gan.py --n 4800 --epochs 20
"""
import argparse
import copy
import json
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from dcsentinel import config as C, simulator as S, viz as V
from dcsentinel.gan import (N_COND, NZ, Discriminator, Generator, from_temperature,
                            init_weights, to_temperature)


def build_data(n, seed):
    rng = np.random.default_rng(seed)
    xs = np.empty((n, 1, C.GAN_SIZE, C.GAN_SIZE), np.float32)
    cond = np.arange(n) % N_COND
    for i in range(n):
        hot, per = S.condition_flags(int(cond[i]))
        T, _, _ = S.sample(rng, hotspot=hot, person=per)
        T = cv2.resize(T, (C.GAN_SIZE, C.GAN_SIZE), interpolation=cv2.INTER_AREA)
        xs[i, 0] = from_temperature(np.clip(T, C.GAN_T_MIN, C.GAN_T_MAX))
    return xs, cond


def tile(x, cond_rows, per_row, scale=2):
    """[-1,1] tensors -> colour-mapped grid, one row per condition."""
    T = to_temperature(x.squeeze(1).cpu().numpy())
    ims = [cv2.resize(V.colorize(t), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST) for t in T]
    return V.grid(ims, per_row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out_dir = C.RESULTS_DIR / "gan_samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    C.WEIGHTS_DIR.mkdir(exist_ok=True)

    t0 = time.time()
    xs, cond = build_data(args.n, seed=777)
    print(f"built {args.n} training frames in {time.time() - t0:.1f}s")
    X, Y = torch.from_numpy(xs), torch.eye(N_COND)[torch.from_numpy(cond)]

    G, D = Generator(), Discriminator()
    G.apply(init_weights)
    D.apply(init_weights)
    G_ema = copy.deepcopy(G).eval()           # exponential moving average of G -> cleaner samples
    for p in G_ema.parameters():
        p.requires_grad_(False)
    oG = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    oD = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))

    per_row = 8
    z_fixed = torch.randn(N_COND * per_row, NZ, generator=torch.Generator().manual_seed(42))
    c_fixed = torch.eye(N_COND).repeat_interleave(per_row, 0)

    log, step = [], 0
    for ep in range(args.epochs):
        t0 = time.time()
        perm = torch.from_numpy(rng.permutation(len(X)))
        sd = sg = 0.0
        n = 0
        for s in range(0, len(X) - args.batch + 1, args.batch):
            idx = perm[s:s + args.batch]
            real, c = X[idx], Y[idx]
            z = torch.randn(len(idx), NZ)
            fake = G(z, c)
            # --- discriminator: real -> 0.9 (one-sided label smoothing), fake -> 0
            d_real, d_fake = D(real, c), D(fake.detach(), c)
            lD = (F.binary_cross_entropy_with_logits(d_real, torch.full_like(d_real, 0.9)) +
                  F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake)))
            oD.zero_grad()
            lD.backward()
            oD.step()
            # --- generator: fool D
            d_gen = D(fake, c)
            lG = F.binary_cross_entropy_with_logits(d_gen, torch.ones_like(d_gen))
            oG.zero_grad()
            lG.backward()
            oG.step()
            step += 1
            decay = min(args.ema, (1 + step) / (10 + step))   # warm-up: early steps follow G closely
            with torch.no_grad():                 # EMA update (weights + BN statistics)
                for pe, pg in zip(G_ema.parameters(), G.parameters()):
                    pe.lerp_(pg, 1 - decay)
                for be, bg in zip(G_ema.buffers(), G.buffers()):
                    be.copy_(bg)
            sd, sg, n = sd + lD.item(), sg + lG.item(), n + 1
        rec = {"epoch": ep + 1, "loss_D": round(sd / n, 4), "loss_G": round(sg / n, 4),
               "sec": round(time.time() - t0, 1)}
        log.append(rec)
        print(json.dumps(rec))
        if (ep + 1) % 5 == 0 or ep == 0 or ep + 1 == args.epochs:
            G.eval()
            with torch.no_grad():
                cv2.imwrite(str(out_dir / f"epoch_{ep + 1:02d}.png"), tile(G_ema(z_fixed, c_fixed), N_COND, per_row))
                cv2.imwrite(str(out_dir / f"epoch_{ep + 1:02d}_raw.png"), tile(G(z_fixed, c_fixed), N_COND, per_row))
            G.train()
            torch.save(G_ema.state_dict(), C.WEIGHTS_DIR / "generator.pt")
            torch.save(G.state_dict(), C.WEIGHTS_DIR / "generator_raw.pt")

    G = G_ema
    (C.RESULTS_DIR / "train_gan_log.json").write_text(json.dumps(log, indent=1))

    # real vs generated comparison: each row = one condition, left 6 real | right 6 generated
    rows = []
    with torch.no_grad():
        for k in range(N_COND):
            real = X[torch.from_numpy(np.nonzero(cond == k)[0][:6])]
            fake = G(torch.randn(6, NZ), torch.eye(N_COND)[[k] * 6])
            rows.append(torch.cat([real, fake]))
    cv2.imwrite(str(C.RESULTS_DIR / "gan_real_vs_generated.png"), tile(torch.cat(rows), N_COND, 12))
    print(f"generator -> {C.WEIGHTS_DIR / 'generator.pt'}")


if __name__ == "__main__":
    main()
