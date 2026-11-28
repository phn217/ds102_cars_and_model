#asm 3 - soft-margin SVM (numpy, hinge loss) huấn luyện bằng SGD trên dữ liệu xe
import argparse
import itertools
import config
import preprocessing
from metrics import format_metrics
from svm import SVM

def tune(data: dict) -> dict:
    """Chọn (C, lr) cho F1 cao nhất trên tập val"""
    best, best_f1 = None, -1.0
    grid = list(itertools.product(config.TUNE_GRID["C"], config.TUNE_GRID["lr"]))
    for C, lr in grid:
        params = {**config.SVM_PARAMS, "C": C, "lr": lr}
        model = SVM(**params).fit(data["X_train"], data["y_train"], verbose=False)
        m = model.evaluate(data["X_val"], data["y_val"])
        print(f"  C={C:<6} lr={lr:<6} val f1={m['f1']:.4f}  loss={model.history[-1]:.4f}")
        if m["f1"] > best_f1:
            best, best_f1 = params, m["f1"]
    print(f"-> Chọn C={best['C']}, lr={best['lr']} (val f1={best_f1:.4f})")
    return best

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true", help="tìm siêu tham số trên tập val")
    args = parser.parse_args()

    data = preprocessing.prepare_data()
    print(f"Ngưỡng giá: {data['stats']['price_threshold']:.0f} triệu "
          f"(+1: đắt, -1: rẻ) | số đặc trưng: {len(data['feature_names'])}")

    params = tune(data) if args.tune else config.SVM_PARAMS
    model = SVM(**params)
    model.fit(data["X_train"], data["y_train"])

    print("\nLoss theo epoch:")
    for epoch, loss in enumerate(model.history, start=1):
        if epoch == 1 or epoch % 5 == 0 or epoch == len(model.history):
            print(f"  epoch {epoch:>3}/{len(model.history)}  loss={loss:.4f}")

    print()
    for name in ("train", "val", "test"):
        m = model.evaluate(data[f"X_{name}"], data[f"y_{name}"])
        print(format_metrics(m, name))

if __name__ == "__main__":
    main()
