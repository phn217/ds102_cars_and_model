from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "cars_raw.csv"
SEED = 42
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# Tiền xử lý
REF_YEAR = 2026          # car_age = REF_YEAR - year
KM_MAX = 1_000_000       # km lớn hơn mức này coi là dữ liệu rác (có dòng tới 4.29 tỉ)
SEATS_MAX = 16           # chặn số ghế quá lớn (xe khách 29, 47 chỗ...)
TOP_PROVINCES = 10       # chỉ one-hot cho 10 tỉnh/thành xuất hiện nhiều nhất trong train

# SVM soft-margin tự cài (asm3)
# Hàm mục tiêu: 0.5 * ||w||^2 + C * mean(max(0, 1 - y * f(x)))
SVM_PARAMS = {
    "C": 10.0,
    "lr": 0.01,
    "epochs": 30,
    "batch_size": 64,
    "lr_decay": 0.05,    # lr_t = lr / (1 + lr_decay * epoch)
}

# Lưới tìm siêu tham số trên tập val (asm3.py --tune)
TUNE_GRID = {
    "C": [0.1, 1.0, 10.0, 100.0],
    "lr": [0.001, 0.01, 0.05],
}
