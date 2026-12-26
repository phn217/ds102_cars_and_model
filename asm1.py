#asm 1 - K-means (numpy, EM), 3 cụm cùng kích thước 200 điểm, Sigma = I
import argparse
import numpy as np
import config
from experiment import report, robustness

def init_analysis(y: np.ndarray, runs: list, s: dict):
    two_in_83 = lambda r: np.sum(r["init_labels"] == 1) >= 2
    bad = [r for r, h in zip(runs, s["hit"]) if not h]
    good = [r for r, h in zip(runs, s["hit"]) if h]
    p = 1 / 3   # xác suất một tâm khởi tạo rơi vào cụm (8,3)
    res = {
        "n_bad": len(bad),
        "bad_two_in_83": sum(two_in_83(r) for r in bad),
        "all_two_in_83": sum(two_in_83(r) for r in runs),
        "theory_two_in_83": 3 * p ** 2 * (1 - p) + p ** 3,
        "iter_good": float(np.mean([r["n_iter"] for r in good])),
        "iter_bad": float(np.mean([r["n_iter"] for r in bad])) if bad else float("nan"),
    }
    print(f"Số lần rơi vào cực tiểu xấu: {res['n_bad']}/{len(runs)}")
    print(f"  trong đó có >= 2 tâm khởi tạo thuộc cụm (8,3): {res['bad_two_in_83']}/{res['n_bad']}")
    print(f"Tổng số lần có >= 2 tâm khởi tạo thuộc cụm (8,3): {res['all_two_in_83']}/{len(runs)} "
          f"(lý thuyết: 3*(1/3)^2*(2/3) + (1/3)^3 = {res['theory_two_in_83']:.1%})")
    print(f"Số vòng EM TB: nghiệm tốt={res['iter_good']:.1f}  cực tiểu xấu={res['iter_bad']:.1f}")
    return res

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=config.N_RUNS, help="số lần khởi tạo ngẫu nhiên")
    parser.add_argument("--robust", action="store_true", help="kiểm tra lại trên nhiều bộ dữ liệu")
    args = parser.parse_args()

    X, y, runs, s = report(1, args.runs)
    print()
    init_analysis(y, runs, s)
    if args.robust:
        print()
        robustness(1, n_runs=args.runs)

if __name__ == "__main__":
    main()
