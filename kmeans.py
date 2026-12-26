import numpy as np

class KMeans:
    def __init__(self, K: int, max_iter: int = 100, tol: float = 1e-6, seed: int = None):
        self.K = K
        self.max_iter = max_iter
        self.tol = tol
        self.rng = np.random.default_rng(seed)
        self.centroids = None
        self.init_centroids_ = None  # tâm khởi tạo, giữ lại để phân tích
        self.labels = None
        self.history = []            # J sau mỗi vòng EM
        self.n_iter = 0

    def init_centroids(self, X: np.ndarray):
        '''
            X (N, d) -> chọn ngẫu nhiên K điểm khác nhau làm tâm ban đầu (K, d)
        '''
        N = X.shape[0]
        return X[self.rng.choice(N, self.K, replace=False)].copy()

    def assign_labels(self, X: np.ndarray):
        D = np.sum((X[:, None, :] - self.centroids[None, :, :]) ** 2, axis=2) # (N, K)
        return np.argmin(D, axis=1) # (N, )

    def has_converged(self, new_centroids: np.ndarray, centroids: np.ndarray):
        return np.max(np.abs(new_centroids - centroids)) < self.tol

    def update_centroids(self, X: np.ndarray, labels: np.ndarray):
        d = X.shape[1]
        centroids = np.zeros((self.K, d))
        for k in range(self.K):
            Xk = X[labels == k, :] # (N_k, d)
            if len(Xk) == 0:   # cụm rỗng: giữ tâm cũ để tránh NaN
                centroids[k] = self.centroids[k]
            else:
                centroids[k] = np.mean(Xk, axis=0)
        return centroids

    def compute_loss(self, X: np.ndarray, labels: np.ndarray):
        '''
            J với tâm hiện tại và nhãn cho trước
        '''
        return float(np.sum((X - self.centroids[labels]) ** 2))

    def fit(self, X: np.ndarray) -> tuple:
        self.centroids = self.init_centroids(X)
        self.init_centroids_ = self.centroids.copy()
        self.history = []

        for it in range(1, self.max_iter + 1):
            labels = self.assign_labels(X)                     
            self.history.append(self.compute_loss(X, labels))
            new_centroids = self.update_centroids(X, labels)   
            converged = self.has_converged(new_centroids, self.centroids)
            self.centroids = new_centroids
            if converged:
                break

        self.n_iter = it
        self.labels = self.assign_labels(X)
        self.loss = self.compute_loss(X, self.labels)
        return self.centroids, self.labels

    def predict(self, X: np.ndarray):
        return self.assign_labels(X)