# Cấu hình chung cho asm 1, 2, 3 (K-means trên dữ liệu Gaussian 2 chiều)
SEED = 42          # seed sinh dữ liệu
K = 3
N_RUNS = 100       # số lần khởi tạo ngẫu nhiên cho mỗi asm
N_DATA_SEEDS = 10  # số bộ dữ liệu khác nhau khi kiểm tra lại kết luận 
REL_TOL = 1e-3     # J sai khác dưới 0.1% so với J nhỏ nhất thì coi là cùng nghiệm

MEANS = ((2, 2), (8, 3), (3, 6))
SIGMA_1 = ((1, 0), (0, 1))
SIGMA_2 = ((10, 0), (0, 1))

# Số điểm và covariance của 3 cụm theo đề từng assignment
ASSIGNMENTS = {
    1: {"sizes": (200, 200, 200),   "covs": (SIGMA_1, SIGMA_1, SIGMA_1)},
    2: {"sizes": (1200, 200, 1000), "covs": (SIGMA_1, SIGMA_1, SIGMA_1)},
    3: {"sizes": (200, 200, 200),   "covs": (SIGMA_1, SIGMA_1, SIGMA_2)},
}
