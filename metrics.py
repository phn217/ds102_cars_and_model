import numpy as np

def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, positive: int = 1):
    """Trả về (TP, FP, FN, TN) với lớp dương là `positive`"""
    pos_true = y_true == positive
    pos_pred = y_pred == positive
    tp = int(np.sum(pos_true & pos_pred))
    fp = int(np.sum(~pos_true & pos_pred))
    fn = int(np.sum(pos_true & ~pos_pred))
    tn = int(np.sum(~pos_true & ~pos_pred))
    return tp, fp, fn, tn

def precision(y_true, y_pred, positive: int = 1) -> float:
    tp, fp, _, _ = confusion_matrix(y_true, y_pred, positive)
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0

def recall(y_true, y_pred, positive: int = 1) -> float:
    tp, _, fn, _ = confusion_matrix(y_true, y_pred, positive)
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0

def f1(y_true, y_pred, positive: int = 1) -> float:
    p = precision(y_true, y_pred, positive)
    r = recall(y_true, y_pred, positive)
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0

def accuracy(y_true, y_pred) -> float:
    return float(np.mean(y_true == y_pred))

def evaluate(y_true: np.ndarray, y_pred: np.ndarray, positive: int = 1) -> dict:
    """Precision / Recall / F1 của lớp dương (mặc định +1 = xe giá cao) và accuracy"""
    tp, fp, fn, tn = confusion_matrix(y_true, y_pred, positive)
    return {
        "precision": precision(y_true, y_pred, positive),
        "recall": recall(y_true, y_pred, positive),
        "f1": f1(y_true, y_pred, positive),
        "accuracy": accuracy(y_true, y_pred),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }

def format_metrics(m: dict, title: str = "") -> str:
    line = (f"precision={m['precision']:.4f}  recall={m['recall']:.4f}  "
            f"f1={m['f1']:.4f}  acc={m['accuracy']:.4f}  "
            f"(TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']})")
    return f"{title:<6}{line}" if title else line

def print_comparison(results: dict, splits=("train", "val", "test")):
    """In bảng so sánh. results = {tên thí nghiệm: {"train": metrics, "val": metrics, "test": metrics}}"""
    print(f"{'Thí nghiệm':<30}{'Tập':<7}{'Precision':>10}{'Recall':>9}{'F1':>8}{'Acc':>8}")
    for name, per_split in results.items():
        for split in splits:
            if split in per_split:
                m = per_split[split]
                print(f"{name:<30}{split:<7}{m['precision']:>10.4f}{m['recall']:>9.4f}"
                      f"{m['f1']:>8.4f}{m['accuracy']:>8.4f}")