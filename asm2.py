#asm 2 - K-means (numpy, EM), cụm (2,2): 1200 điểm, (8,3): 200 điểm, (3,6): 1000 điểm, Sigma = I
import argparse
import numpy as np
import config
from config import MEANS, ASSIGNMENTS
from experiment import report, robustness

def size_analysis(y: np.ndarray, runs: list, s: dict):
    sizes = ASSIGNMENTS[2]["sizes"]
    p = sizes[1] / sum(sizes)   # xác suất một tâm khởi tạo rơi vào cụm nhỏ (8,3)
    res = {
        "assigned": np.bincount(s["best"]["y_pred"], minlength=len(sizes)).tolist(),
        "all_two_in_83": sum(np.sum(r["init_labels"] == 1) >= 2 for r in runs),
        "theory_two_in_83": 3 * p ** 2 * (1 - p) + p ** 3,
        "no_init_in_83": sum(np.sum(r["init_labels"] == 1) == 0 for r in runs),
    }
    print("Số điểm mỗi cụm (thật -> K-means gán, lần tốt nhất):",
          "  ".join(f"{MEANS[k]}: {sizes[k]} -> {res['assigned'][k]}" for k in range(len(sizes))))
    print(f"Số lần không có tâm khởi tạo nào thuộc cụm nhỏ (8,3): {res['no_init_in_83']}/{len(runs)}")
    print(f"Số lần có >= 2 tâm khởi tạo thuộc cụm (8,3): {res['all_two_in_83']}/{len(runs)} "
          f"(lý thuyết với p = {sizes[1]}/{sum(sizes)}: {res['theory_two_in_83']:.1%})")
    return res

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=config.N_RUNS, help="số lần khởi tạo ngẫu nhiên")
    parser.add_argument("--robust", action="store_true", help="kiểm tra lại trên nhiều bộ dữ liệu")
    args = parser.parse_args()

    X, y, runs, s = report(2, args.runs)
    print()
    size_analysis(y, runs, s)
    if args.robust:
        print()
        robustness(2, n_runs=args.runs)

if __name__ == "__main__":
    main()
