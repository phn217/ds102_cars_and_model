import numpy as np
from tqdm import tqdm
import metrics

class SVM:
    """Soft-margin SVM tuyến tính, huấn luyện bằng mini-batch SGD trên hinge loss

    Hàm mục tiêu:  J(w, b) = 0.5 * ||w||^2 + C * mean_n max(0, 1 - y_n * (w.x_n + b))

    Subgradient trên một mini-batch (chỉ các mẫu vi phạm margin y*f(x) < 1 đóng góp):
        dW = W + C * mean_batch(-y * x) trên các mẫu vi phạm
        db =     C * mean_batch(-y)     trên các mẫu vi phạm
    Nhãn y thuộc {-1, +1}.
    """

    def __init__(self, C: float = 1.0, epochs: int = 30, lr: float = 0.01,
                 batch_size: int = 64, lr_decay: float = 0.0, seed: int = 42):
        self.W = None
        self.bias = None
        self.C = C
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.lr_decay = lr_decay
        self.seed = seed
        self.history = []   # loss trung bình mỗi epoch

    def fit(self, X: np.ndarray, y: np.ndarray, verbose: bool = True):
        N, dim = X.shape
        self.W = np.zeros(dim)
        self.bias = 0.0
        self.history = []
        rng = np.random.default_rng(self.seed)

        pbar = tqdm(range(self.epochs), desc="Training", disable=not verbose)
        for epoch in pbar:
            lr = self.lr / (1 + self.lr_decay * epoch)
            order = rng.permutation(N)
            for start in range(0, N, self.batch_size):
                idx = order[start:start + self.batch_size]
                xb, yb = X[idx], y[idx]

                margin = yb * self.decision_function(xb)    # (B,)
                violated = margin < 1   # mẫu nằm trong margin / sai phía

                dW = self.W.copy()
                db = 0.0
                if violated.any():
                    dW = dW - self.C * (yb[violated, None] * xb[violated]).sum(axis=0) / len(idx)
                    db = -self.C * yb[violated].sum() / len(idx)

                self.W -= lr * dW
                self.bias -= lr * db

            loss = self.loss_fn(self.decision_function(X), y)
            self.history.append(loss)
            pbar.set_postfix({"loss": f"{loss:.4f}"})
        return self

    def loss_fn(self, y_hat: np.ndarray, y: np.ndarray) -> float:
        """Hinge loss kèm regularization. y_hat là điểm số f(x) (chưa qua sign)"""
        hinge = np.maximum(0.0, 1.0 - y * y_hat)
        return float(0.5 * self.W @ self.W + self.C * hinge.mean())

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """X: (N, dim) -> điểm số (N,)."""
        return X @ self.W + self.bias

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Nhãn dự đoán thuộc {-1, +1}."""
        return np.where(self.decision_function(X) >= 0, 1, -1)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        return metrics.evaluate(y, self.predict(X))
