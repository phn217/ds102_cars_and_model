# Phần dùng chung cho asm 1, 2, 3: sinh dữ liệu, chạy K-means nhiều lần, đánh giá
import itertools
import numpy as np
import config
from config import K, MEANS, ASSIGNMENTS
from kmeans import KMeans

def make_data(asm: int, seed: int = config.SEED):
    '''
        Trả về X (N, 2) và nhãn gốc y (N, ) với 0: (2,2), 1: (8,3), 2: (3,6)
    '''
    np.random.seed(seed)
    sizes, covs = ASSIGNMENTS[asm]["sizes"], ASSIGNMENTS[asm]["covs"]

    X_1 = np.random.multivariate_normal(
        MEANS[0],
        covs[0],
        size=sizes[0]
    )

    X_2 = np.random.multivariate_normal(
        MEANS[1],
        covs[1],
        size=sizes[1]
    )

    X_3 = np.random.multivariate_normal(
        MEANS[2],
        covs[2],
        size=sizes[2]
    )

    X = np.concatenate([X_1, X_2, X_3], axis=0)
    y = np.repeat(np.arange(K), sizes)
    return X, y

def match_labels(y_true: np.ndarray, y_pred: np.ndarray):
    best, best_perm, best_acc = None, None, -1.0
    for perm in itertools.permutations(range(K)):
        mapped = np.array(perm)[y_pred]
        acc = np.mean(mapped == y_true)
        if acc > best_acc:
            best, best_perm, best_acc = mapped, np.array(perm), acc
    return best, best_perm

def run_many(X: np.ndarray, y: np.ndarray, n_runs: int):
    '''
        Chạy K-means n_runs lần, mỗi lần một seed khởi tạo khác nhau
    '''
    runs = []
    for seed in range(n_runs):
        model = KMeans(K, seed=seed)
        model.fit(X)
        y_pred, perm = match_labels(y, model.labels)
        centroids = np.zeros_like(model.centroids)
        centroids[perm] = model.centroids   # sắp tâm theo thứ tự cụm gốc
        # tâm khởi tạo là các điểm dữ liệu -> đếm xem chúng rơi vào bao nhiêu cụm gốc khác nhau
        init_idx = [np.argmin(np.sum((X - c) ** 2, axis=1)) for c in model.init_centroids_]
        runs.append({
            "seed": seed,
            "init_labels": y[init_idx],          
            "init_cover": len(set(y[init_idx])),
            "model": model,
            "loss": model.loss,
            "n_iter": model.n_iter,
            "acc": float(np.mean(y_pred == y)),
            "y_pred": y_pred,
            "centroids": centroids,
        })
    return runs

def summarize(runs: list, rel_tol: float = config.REL_TOL):
    losses = np.array([r["loss"] for r in runs])
    best_loss = losses.min()
    hit = np.abs(losses - best_loss) <= rel_tol * best_loss  # lần chạy đạt J nhỏ nhất (sai khác < 0.1%)
    return {
        "best": runs[int(np.argmin(losses))],
        "worst": runs[int(np.argmax(losses))],
        "hit": hit,
        "hit_rate": float(hit.mean()),
        "loss_min": float(best_loss),
        "loss_max": float(losses.max()),
        "n_iter_mean": float(np.mean([r["n_iter"] for r in runs])),
    }

def cluster_recall(y: np.ndarray, y_pred: np.ndarray):
    return [float(np.mean(y_pred[y == k] == k)) for k in range(K)]

def bayes_accuracy(X: np.ndarray, y: np.ndarray, asm: int):
    sizes, covs = ASSIGNMENTS[asm]["sizes"], ASSIGNMENTS[asm]["covs"]
    scores = np.zeros((X.shape[0], K))
    for k in range(K):
        S = np.array(covs[k], dtype=float)
        diff = X - np.array(MEANS[k])
        maha = np.sum(diff @ np.linalg.inv(S) * diff, axis=1)
        scores[:, k] = np.log(sizes[k] / sum(sizes)) - 0.5 * np.log(np.linalg.det(S)) - 0.5 * maha
    return float(np.mean(np.argmax(scores, axis=1) == y))

def report(asm: int, n_runs: int = config.N_RUNS):
    '''
        Sinh dữ liệu của assignment, chạy K-means n_runs lần, in tổng kết
    '''
    X, y = make_data(asm)
    runs = run_many(X, y, n_runs)
    s = summarize(runs)
    best = s["best"]

    print(f"===== Assignment {asm}: sizes={ASSIGNMENTS[asm]['sizes']} | {n_runs} lần khởi tạo =====")
    print(f"J nhỏ nhất={s['loss_min']:.2f}  J lớn nhất={s['loss_max']:.2f}  "
          f"tỉ lệ đạt J nhỏ nhất={s['hit_rate']:.0%}  số vòng EM TB={s['n_iter_mean']:.1f}")
    print(f"Accuracy: tốt nhất={best['acc']:.4f}  tệ nhất={s['worst']['acc']:.4f}  "
          f"(mốc Bayes với tham số thật={bayes_accuracy(X, y, asm):.4f})")
    for c in range(1, K + 1):
        sel = [h for r, h in zip(runs, s["hit"]) if r["init_cover"] == c]
        if sel:
            print(f"  tâm khởi tạo rơi vào {c} cụm gốc: {len(sel):>3} lần, đạt J nhỏ nhất {np.mean(sel):.0%}")
    print("Recall từng cụm (lần tốt nhất):",
          "  ".join(f"{MEANS[k]}={r:.3f}" for k, r in enumerate(cluster_recall(y, best["y_pred"]))))
    print("Tâm tìm được (lần tốt nhất):")
    for k, c in enumerate(best["centroids"]):
        print(f"  cụm gốc {MEANS[k]} -> ({c[0]:.3f}, {c[1]:.3f})")
    return X, y, runs, s

def robustness(asm: int, n_data_seeds: int = config.N_DATA_SEEDS, n_runs: int = config.N_RUNS):
    '''
        Sinh lại dữ liệu với seed 0..n_data_seeds-1 để xem kết luận có phụ thuộc bộ dữ liệu không
    '''
    hit, acc, bay = [], [], []
    for ds in range(n_data_seeds):
        X, y = make_data(asm, seed=ds)
        s = summarize(run_many(X, y, n_runs))
        hit.append(s["hit_rate"]); acc.append(s["best"]["acc"]); bay.append(bayes_accuracy(X, y, asm))
    res = {"hit_mean": float(np.mean(hit)), "hit_min": float(np.min(hit)),
           "acc_mean": float(np.mean(acc)), "bayes_mean": float(np.mean(bay))}
    print(f"[{n_data_seeds} bộ dữ liệu] tỉ lệ đạt J min TB={res['hit_mean']:.1%} (thấp nhất {res['hit_min']:.0%})  "
          f"acc K-means TB={res['acc_mean']:.4f}  acc Bayes TB={res['bayes_mean']:.4f}")
    return res
