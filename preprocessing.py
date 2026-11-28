#Tiền xử lý dữ liệu xe: tạo nhãn ±1 theo median giá, tạo đặc trưng, chia tập, chuẩn hóa
import numpy as np
import pandas as pd
import config

def load_raw(path=config.DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")

def split_indices(n: int, val_size=config.VAL_SIZE, test_size=config.TEST_SIZE, seed=config.SEED):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_test = int(n * test_size)
    n_val = int(n * val_size)
    return idx[n_test + n_val:], idx[n_test:n_test + n_val], idx[:n_test]   # train, val, test

def make_labels(price: pd.Series, threshold: float) -> np.ndarray:
    """+1 nếu giá > ngưỡng (xe giá cao), -1 nếu ngược lại"""
    return np.where(price.to_numpy() > threshold, 1, -1)

def numeric_features(df: pd.DataFrame, km_fill: float) -> pd.DataFrame:
    km = df["km"].where(df["km"] <= config.KM_MAX)  # bỏ giá trị rác
    km = km.mask(df["condition"] == "mới", 0.0) # xe mới: 0 km
    km_missing = km.isna().astype(float)
    km = km.fillna(km_fill)

    out = pd.DataFrame(index=df.index)
    out["car_age"] = config.REF_YEAR - df["year"]
    out["log_km"] = np.log1p(km)
    out["km_missing"] = km_missing
    out["engine_l"] = df["engine_l"]    # điền thiếu sau (cần median của train)
    out["engine_missing"] = df["engine_l"].isna().astype(float)
    out["seats"] = df["seats"].clip(upper=config.SEATS_MAX)
    out["is_new"] = (df["condition"] == "mới").astype(float)
    out["imported"] = (df["origin"] == "nhập khẩu").astype(float)
    out["automatic"] = (df["gearbox"] == "tự động").astype(float)
    return out

def one_hot(series: pd.Series, categories: list, prefix: str) -> pd.DataFrame:
    """One-hot theo danh sách categories cố định (giá trị lạ -> toàn 0)"""
    return pd.DataFrame(
        {f"{prefix}_{c}": (series == c).astype(float) for c in categories},
        index=series.index,
    )

def build_features(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    X = numeric_features(df, stats["km_fill"])
    X["engine_l"] = X["engine_l"].fillna(stats["engine_fill"])
    X = pd.concat([
        X,
        one_hot(df["fuel"], stats["fuels"], "fuel"),
        one_hot(df["brand"], stats["brands"], "brand"),
        one_hot(df["province"], stats["provinces"], "province"),
    ], axis=1)
    return X

def fit_stats(train_df: pd.DataFrame) -> dict:
    """Thống kê tính từ tập train"""
    km = train_df["km"].where(train_df["km"] <= config.KM_MAX)
    km = km.mask(train_df["condition"] == "mới", 0.0)
    return {
        "price_threshold": float(train_df["price_million"].median()),
        "km_fill": float(km.median()),
        "engine_fill": float(train_df["engine_l"].median()),
        "fuels": sorted(train_df["fuel"].dropna().unique()),
        "brands": sorted(train_df["brand"].dropna().unique()),
        "provinces": list(train_df["province"].value_counts().head(config.TOP_PROVINCES).index),
    }

def prepare_data(path=config.DATA_PATH) -> dict:
    """Trả về dict gồm X_train, y_train, X_val, y_val, X_test, y_test, feature_names, stats"""
    df = load_raw(path)
    tr, va, te = split_indices(len(df))
    train_df, val_df, test_df = df.iloc[tr], df.iloc[va], df.iloc[te]

    stats = fit_stats(train_df)
    X_tr = build_features(train_df, stats)
    X_va = build_features(val_df, stats)
    X_te = build_features(test_df, stats)

    mean = X_tr.mean()
    std = X_tr.std(ddof=0).replace(0, 1.0)
    X_tr, X_va, X_te = [((x - mean) / std).to_numpy(dtype=np.float64) for x in (X_tr, X_va, X_te)]

    thr = stats["price_threshold"]
    return {
        "X_train": X_tr, "y_train": make_labels(train_df["price_million"], thr),
        "X_val": X_va, "y_val": make_labels(val_df["price_million"], thr),
        "X_test": X_te, "y_test": make_labels(test_df["price_million"], thr),
        "feature_names": list(build_features(train_df.head(1), stats).columns),
        "stats": stats,
    }

if __name__ == "__main__":
    d = prepare_data()
    print("Ngưỡng giá (median train):", d["stats"]["price_threshold"], "triệu")
    for name in ("train", "val", "test"):
        X, y = d[f"X_{name}"], d[f"y_{name}"]
        print(f"{name:<5} X={X.shape}  +1: {np.mean(y == 1):.3f}  -1: {np.mean(y == -1):.3f}")
    print("Số đặc trưng:", len(d["feature_names"]))
