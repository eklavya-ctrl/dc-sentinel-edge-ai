"""Train SentinelNet (detection + segmentation) on simulated thermal frames.

Fresh synthetic frames are generated every epoch, so the network never sees
the same image twice (an "infinite" dataset - no overfitting to a fixed set).

    python train_sentinel.py --epochs 12 --per-epoch 3000
"""
import argparse
import json
import time

import numpy as np
import torch

from dcsentinel import config as C, simulator as S
from dcsentinel.metrics import DetMeter, SegMeter
from dcsentinel.model import SentinelNet, build_targets, count_params, total_loss
from dcsentinel.postprocess import decode_detections, preprocess


def make_batches(temps, masks, boxes, batch, rng, augment=True):
    idx = rng.permutation(len(temps))
    for s in range(0, len(idx) - batch + 1, batch):
        b = idx[s:s + batch]
        x = np.stack([preprocess(temps[i])[0] for i in b])
        seg = masks[b].astype(np.int64)
        bx = [boxes[i].copy() for i in b]
        if augment:                                   # random horizontal flip
            flip = rng.random(len(b)) < 0.5
            x[flip] = x[flip, :, :, ::-1]
            seg[flip] = seg[flip, :, ::-1]
            for k in np.nonzero(flip)[0]:
                if len(bx[k]):
                    x0 = C.IMG_SIZE - bx[k][:, 3]
                    bx[k][:, 3] = C.IMG_SIZE - bx[k][:, 1]
                    bx[k][:, 1] = x0
        t = [build_targets(q) for q in bx]
        yield (torch.from_numpy(np.ascontiguousarray(x)),
               {"hm": torch.from_numpy(np.stack([q[0] for q in t])),
                "wh": torch.from_numpy(np.stack([q[1] for q in t])),
                "off": torch.from_numpy(np.stack([q[2] for q in t])),
                "mask": torch.from_numpy(np.stack([q[3] for q in t])),
                "seg": torch.from_numpy(np.ascontiguousarray(seg))})


@torch.no_grad()
def evaluate(model, temps, masks, boxes, batch=50):
    model.eval()
    det, seg = DetMeter(len(C.DET_CLASSES)), SegMeter(len(C.SEG_CLASSES))
    for s in range(0, len(temps), batch):
        x = torch.from_numpy(np.concatenate([preprocess(t) for t in temps[s:s + batch]]))
        hm, wh, off, sg = [o.numpy() for o in model(x)]
        pred = sg.argmax(1)
        for k in range(len(x)):
            det.update(decode_detections(hm[k], wh[k], off[k], threshold=0.05), boxes[s + k])
            seg.update(pred[k], masks[s + k])
    model.train()
    return det.ap(), seg.iou()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--per-epoch", type=int, default=3000, help="fresh frames per epoch")
    ap.add_argument("--val", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    C.WEIGHTS_DIR.mkdir(exist_ok=True)
    C.RESULTS_DIR.mkdir(exist_ok=True)

    model = SentinelNet()
    print(f"SentinelNet: {count_params(model):,} parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (args.per_epoch // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.15)

    vt, vm, vb = S.make_dataset(args.val, seed=12345)        # fixed validation set
    log, best = [], -1.0
    for ep in range(args.epochs):
        t0 = time.time()
        temps, masks, boxes = S.make_dataset(args.per_epoch, seed=1000 + args.seed * 100 + ep)
        run = {}
        for n, (x, tgt) in enumerate(make_batches(temps, masks, boxes, args.batch, rng), 1):
            loss, parts = total_loss(model(x), tgt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            for k, v in parts.items():
                run[k] = run.get(k, 0) + v
        run = {k: v / n for k, v in run.items()}
        ap_c, iou_c = evaluate(model, vt, vm, vb)
        score = (ap_c.mean() + iou_c.mean()) / 2
        rec = {"epoch": ep + 1, **{f"loss_{k}": round(v, 4) for k, v in run.items()},
               "AP_person": round(float(ap_c[0]), 4), "AP_hotspot": round(float(ap_c[1]), 4),
               "mAP50": round(float(ap_c.mean()), 4),
               **{f"IoU_{c}": round(float(v), 4) for c, v in zip(C.SEG_CLASSES, iou_c)},
               "mIoU": round(float(iou_c.mean()), 4), "sec": round(time.time() - t0, 1)}
        log.append(rec)
        print(json.dumps(rec))
        if score > best:
            best = score
            torch.save(model.state_dict(), C.WEIGHTS_DIR / "sentinel.pt")
    (C.RESULTS_DIR / "train_sentinel_log.json").write_text(json.dumps(log, indent=1))
    print(f"best (mAP50 + mIoU)/2 = {best:.4f}; weights -> {C.WEIGHTS_DIR / 'sentinel.pt'}")


if __name__ == "__main__":
    main()
