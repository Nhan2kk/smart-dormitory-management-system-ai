"""Các thuật toán không giám sát dùng để so sánh với Isolation Forest (phục vụ bài báo).

Mọi model ở đây có ``fit(X)`` và ``decision_function(X)`` (lớn = bình thường), nên đi qua đúng
pipeline của ``trainer.train_models``: cùng đặc trưng, cùng cách chia dữ liệu, cùng hiệu chỉnh
phân vị và cùng ngưỡng 0,70. Chỉ thuật toán chấm điểm thay đổi.

Lớp nằm trong package ``app`` để ``joblib`` nạp lại được model đã lưu.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator  # type: ignore[import-untyped]
from sklearn.neighbors import LocalOutlierFactor  # type: ignore[import-untyped]
from sklearn.neural_network import MLPRegressor  # type: ignore[import-untyped]
from sklearn.pipeline import Pipeline  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]
from sklearn.svm import OneClassSVM  # type: ignore[import-untyped]

RANDOM_SEED = 42


class ZScoreDetector(BaseEstimator):  # type: ignore[misc]
    """Ngưỡng z-score: điểm bất thường là |z| lớn nhất trên các đặc trưng đã chuẩn hóa."""

    def fit(self, X: np.ndarray, y: Any = None) -> ZScoreDetector:
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ < 1e-9] = 1.0
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        z = np.abs((np.asarray(X, dtype=float) - self.mean_) / self.scale_)
        return -z.max(axis=1)


class AutoencoderDetector(BaseEstimator):  # type: ignore[misc]
    """Autoencoder MLP (d → 16 → 8 → 16 → d); điểm bất thường là sai số tái tạo (MSE)."""

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (16, 8, 16),
        max_iter: int = 300,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: Any = None) -> AutoencoderDetector:
        X = np.asarray(X, dtype=float)
        self.model_ = MLPRegressor(
            hidden_layer_sizes=self.hidden_layer_sizes,
            activation="relu",
            solver="adam",
            max_iter=self.max_iter,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=self.random_state,
        )
        self.model_.fit(X, X)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        error = np.asarray(((self.model_.predict(X) - X) ** 2).mean(axis=1), dtype=float)
        return -error


class FrozenModel:
    """Bọc một model đã train: ``fit`` không làm gì.

    Dùng để hiệu chỉnh lại phân vị, mức nền và dải bình thường trên dữ liệu mới mà không học lại
    cây (thí nghiệm "hiệu chỉnh lại không huấn luyện lại").
    """

    def __init__(self, model: Any) -> None:
        self.model = model

    def fit(self, X: np.ndarray, y: Any = None) -> FrozenModel:
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.decision_function(X))


def scaled(estimator: Any) -> Pipeline:
    """OCSVM, LOF, AE, z-score nhạy với thang đo nên chuẩn hóa; scaler chỉ fit trên tập train."""
    return Pipeline([("scaler", StandardScaler()), ("model", estimator)])


def ocsvm(nu: float = 0.01, gamma: str | float = "scale") -> Pipeline:
    return scaled(OneClassSVM(kernel="rbf", nu=nu, gamma=gamma, cache_size=1000))


def lof(n_neighbors: int = 35) -> Pipeline:
    return scaled(
        LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True, contamination=0.01, n_jobs=-1)
    )


def autoencoder(hidden: tuple[int, ...] = (16, 8, 16)) -> Pipeline:
    return scaled(AutoencoderDetector(hidden_layer_sizes=hidden))


def zscore() -> Pipeline:
    # ZScoreDetector tự chuẩn hóa theo trung bình/độ lệch chuẩn của tập train.
    return Pipeline([("model", ZScoreDetector())])
