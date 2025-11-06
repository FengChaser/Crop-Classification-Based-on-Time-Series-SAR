# utils/metrics.py
import torch
import numpy as np

def fast_hist(true, pred, num_classes, ignore_index=None):
    # true,pred: (N,H,W) tensor
    true = true.view(-1).cpu().numpy()
    pred = pred.view(-1).cpu().numpy()
    if ignore_index is not None:
        m = (true != ignore_index)
        true = true[m]; pred = pred[m]
    k = (true >= 0) & (true < num_classes)
    hist = np.bincount(num_classes * true[k].astype(int) + pred[k].astype(int),
                       minlength=num_classes**2).reshape(num_classes, num_classes)
    return hist

def compute_iou(hist):
    iu = np.diag(hist) / (hist.sum(1) + hist.sum(0) - np.diag(hist) + 1e-6)
    return iu

def pixel_accuracy(hist):
    return np.diag(hist).sum() / (hist.sum() + 1e-6)

def compute_kappa(hist):
    total = hist.sum()
    if total == 0:
        return 0.0
    po = np.diag(hist).sum() / total
    row_sum = hist.sum(axis=1)
    col_sum = hist.sum(axis=0)
    pe = (row_sum * col_sum).sum() / (total * total + 1e-6)
    return (po - pe) / (1 - pe + 1e-6)

def compute_f1(hist):
    tp = np.diag(hist)
    fp = hist.sum(axis=0) - tp
    fn = hist.sum(axis=1) - tp
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    return f1

class SegMeter:
    def __init__(self, num_classes, ignore_index=None):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.hist = np.zeros((num_classes, num_classes), dtype=np.float64)

    def update(self, y_true, y_pred):
        self.hist += fast_hist(y_true, y_pred, self.num_classes, self.ignore_index)

    def summary(self, exclude: list = None):
        miou_per_class = compute_iou(self.hist)
        f1_per_class = compute_f1(self.hist)
        # 每类 PA（召回）：TP / (TP + FN)
        pa_per_class = np.diag(self.hist) / (self.hist.sum(axis=1) + 1e-6)
        pa = pixel_accuracy(self.hist)
        kappa = compute_kappa(self.hist)

        if exclude:
            keep = [i for i in range(self.num_classes) if i not in exclude]
            miou = np.nanmean(miou_per_class[keep])
            macro_f1 = np.nanmean(f1_per_class[keep])
        else:
            miou = np.nanmean(miou_per_class)
            macro_f1 = np.nanmean(f1_per_class)

        return {
            "mIoU": float(miou),
            "pixel_acc": float(pa),
            "kappa": float(kappa),
            "macro_f1": float(macro_f1),
            "IoU_per_class": miou_per_class.tolist(),
            "F1_per_class": f1_per_class.tolist(),
            "PA_per_class": pa_per_class.tolist(),
        }
