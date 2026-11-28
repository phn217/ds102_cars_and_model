#asm 4: SVM bằng thư viện sklearn (LinearSVC), so sánh với SVM tự cài (asm3)
import time
from sklearn.svm import LinearSVC
import config
import preprocessing
from metrics import evaluate
from svm import SVM

def main():
    data = preprocessing.prepare_data()
    X_tr, y_tr = data["X_train"], data["y_train"]
    print(f"Ngưỡng giá: {data['stats']['price_threshold']:.0f} triệu | "
          f"train={len(y_tr)} val={len(data['y_val'])} test={len(data['y_test'])} | "
          f"số đặc trưng={len(data['feature_names'])}")

    C_sk = config.SVM_PARAMS["C"] / len(y_tr)
    models = {
        "SVM tự cài (SGD)": SVM(**config.SVM_PARAMS),
        "SVM sklearn (LinearSVC)": LinearSVC(loss="hinge", C=C_sk, max_iter=100_000,
                                             random_state=config.SEED),
    }

    results = {}
    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr, verbose=False) if isinstance(model, SVM) else model.fit(X_tr, y_tr)
        results[name] = {
            "time": time.perf_counter() - t0,
            "test": evaluate(data["y_test"], model.predict(data["X_test"])),
        }

    print(f"\n{'Mô hình':<26}{'Precision':>10}{'Recall':>9}{'F1':>8}{'Acc':>8}{'Thời gian':>12}   (test)")
    print("-" * 80)
    for name, r in results.items():
        m = r["test"]
        print(f"{name:<26}{m['precision']:>10.4f}{m['recall']:>9.4f}{m['f1']:>8.4f}"
              f"{m['accuracy']:>8.4f}{r['time']:>10.2f} s")

    own, lib = (results[k]["test"] for k in results)
    print(f"\nChênh lệch (tự cài - sklearn): precision={own['precision'] - lib['precision']:+.4f} "
          f"recall={own['recall'] - lib['recall']:+.4f} f1={own['f1'] - lib['f1']:+.4f}")

if __name__ == "__main__":
    main() 