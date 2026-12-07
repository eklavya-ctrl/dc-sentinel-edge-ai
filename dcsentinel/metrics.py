"""Evaluation metrics: mIoU for segmentation, AP@0.5 for detection."""
from __future__ import annotations

import numpy as np

from .postprocess import box_iou


class SegMeter:
    def __init__(self, n_classes: int):
        self.n = n_classes
        self.cm = np.zeros((n_classes, n_classes), np.int64)

    def update(self, pred: np.ndarray, gt: np.ndarray):
        self.cm += np.bincount(gt.ravel().astype(np.int64) * self.n + pred.ravel(),
                               minlength=self.n ** 2).reshape(self.n, self.n)

    def iou(self) -> np.ndarray:
        tp = np.diag(self.cm)
        return tp / np.maximum(self.cm.sum(0) + self.cm.sum(1) - tp, 1)


class DetMeter:
    """Collects detections / ground truths and computes VOC all-point AP."""

    def __init__(self, n_classes: int, iou_thr: float = 0.5):
        self.n, self.iou_thr = n_classes, iou_thr
        self.records = {c: [] for c in range(n_classes)}   # (score, is_tp)
        self.n_gt = np.zeros(n_classes, np.int64)

    def update(self, dets: list[dict], gt: np.ndarray):
        for c in range(self.n):
            g = gt[gt[:, 0] == c, 1:5] if len(gt) else np.zeros((0, 4))
            self.n_gt[c] += len(g)
            d = sorted([x for x in dets if x["cls"] == c], key=lambda z: -z["score"])
            if not d:
                continue
            ious = box_iou(np.stack([x["box"] for x in d]), g)
            used = np.zeros(len(g), bool)
            for i, x in enumerate(d):
                j = int(np.argmax(ious[i])) if len(g) else -1
                tp = j >= 0 and ious[i, j] >= self.iou_thr and not used[j]
                if tp:
                    used[j] = True
                self.records[c].append((x["score"], tp))

    def ap(self) -> np.ndarray:
        out = np.zeros(self.n)
        for c in range(self.n):
            r = sorted(self.records[c], key=lambda z: -z[0])
            if not r or self.n_gt[c] == 0:
                continue
            tp = np.cumsum([x[1] for x in r])
            fp = np.cumsum([not x[1] for x in r])
            rec = tp / self.n_gt[c]
            prec = tp / np.maximum(tp + fp, 1)
            mrec = np.concatenate([[0], rec, [1]])
            mpre = np.concatenate([[0], prec, [0]])
            for i in range(len(mpre) - 2, -1, -1):
                mpre[i] = max(mpre[i], mpre[i + 1])
            idx = np.nonzero(mrec[1:] != mrec[:-1])[0]
            out[c] = np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])
        return out

    def precision_recall(self, threshold: float):
        pr = []
        for c in range(self.n):
            r = [x for x in self.records[c] if x[0] >= threshold]
            tp = sum(x[1] for x in r)
            pr.append((tp / max(len(r), 1), tp / max(self.n_gt[c], 1)))
        return pr
