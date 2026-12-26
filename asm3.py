#asm 3 - K-means (numpy, EM), cụm (3,6) có Sigma_2 = diag(10, 1), hai cụm còn lại Sigma_1 = I
import argparse
import numpy as np
import config
from experiment import report, robustness

def misassign_analysis(X: np.ndarray, y: np.ndarray, s: dict):
    y_pred = s["best"]["y_pred"]
    wrong = (y == 2) & (y_pred != 2)
    to_83 = wrong & (y_pred == 1)
    res = {
        "wrong": wrong,
        "n_wrong": int(wrong.sum()),
        "to_22": int(np.sum(wrong & (y_pred == 0))),
        "to_83": int(to_83.sum()),
        "to_83_x_min": float(X[to_83, 0].min()) if to_83.any() else float("nan"),
        "others_into_36": int(np.sum((y != 2) & (y_pred == 2))),
    }
    print(f"Điểm của cụm (3,6) bị gán sai: {res['n_wrong']}/{np.sum(y == 2)} "
          f"-> sang (2,2): {res['to_22']}, sang (8,3): {res['to_83']}")
    print(f"  các điểm bị gán sang (8,3) có x >= {res['to_83_x_min']:.2f}")
    print(f"Điểm của các cụm khác bị gán vào (3,6): {res['others_into_36']}")
    return res

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=config.N_RUNS, help="số lần khởi tạo ngẫu nhiên")
    parser.add_argument("--robust", action="store_true", help="kiểm tra lại trên nhiều bộ dữ liệu")
    args = parser.parse_args()

    X, y, runs, s = report(3, args.runs)
    print()
    misassign_analysis(X, y, s)
    if args.robust:
        print()
        robustness(3, n_runs=args.runs)

if __name__ == "__main__":
    main()
