"""Stage 5a: minimum distance and Bayes classifiers, written out in NumPy.

Both expose decision(X) -> (n_samples, n_classes) where the largest value
wins, so they can be compared and combined in the same way.
"""
from __future__ import annotations

import numpy as np


class Standardizer:
    """Zero mean, unit variance per feature (fitted on training data only).

    Without this the minimum distance classifier is dominated by whichever
    descriptor happens to have the largest numeric range.
    """

    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ < 1e-9] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_

    def state(self) -> dict:
        return {"sc_mean": self.mean_, "sc_std": self.std_}

    @classmethod
    def from_state(cls, d) -> "Standardizer":
        s = cls()
        s.mean_, s.std_ = d["sc_mean"], d["sc_std"]
        return s


class MinDistanceClassifier:
    """Assign x to the class whose mean vector is nearest (Euclidean).

    D_j(x) = || x - m_j ||. decision() returns -D_j^2 so larger is better.
    """

    kind = "mindist"

    def fit(self, X: np.ndarray, y: np.ndarray, n_classes: int) -> "MinDistanceClassifier":
        self.means_ = np.zeros((n_classes, X.shape[1]))
        self.seen_ = np.zeros(n_classes, bool)
        for j in range(n_classes):
            if np.any(y == j):
                self.means_[j] = X[y == j].mean(axis=0)
                self.seen_[j] = True
        return self

    def decision(self, X: np.ndarray) -> np.ndarray:
        d2 = ((X[:, None, :] - self.means_[None, :, :]) ** 2).sum(axis=2)
        d2[:, ~self.seen_] = np.inf
        return -d2

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.decision(X).argmax(axis=1)

    def state(self) -> dict:
        return {"means": self.means_, "seen": self.seen_}

    @classmethod
    def from_state(cls, d) -> "MinDistanceClassifier":
        c = cls()
        c.means_, c.seen_ = d["means"], d["seen"].astype(bool)
        return c


class BayesGaussianClassifier:
    """Bayes classifier for Gaussian pattern classes (0-1 loss).

    d_j(x) = ln P(c_j) - 1/2 ln|C_j| - 1/2 (x - m_j)^T C_j^-1 (x - m_j)

    cov_type:
      "full"    one covariance matrix per class (quadratic boundaries)
      "pooled"  one shared covariance matrix (linear boundaries)
      "diag"    per-class variances only (features treated as independent)

    shrinkage blends each covariance with a scaled identity,
        C <- (1 - a) C + a (trace(C) / n) I
    which keeps it invertible when a class has few samples compared with the
    number of features. That is the usual situation with a small dataset.
    """

    kind = "bayes"

    def __init__(self, cov_type: str = "full", shrinkage: float = 0.2,
                 equal_priors: bool = True):
        self.cov_type = cov_type
        self.shrinkage = shrinkage
        self.equal_priors = equal_priors

    def _shrink(self, c: np.ndarray) -> np.ndarray:
        n = c.shape[0]
        a = self.shrinkage
        return (1 - a) * c + a * (np.trace(c) / n) * np.eye(n) + 1e-6 * np.eye(n)

    def fit(self, X: np.ndarray, y: np.ndarray, n_classes: int) -> "BayesGaussianClassifier":
        n = X.shape[1]
        self.means_ = np.zeros((n_classes, n))
        self.seen_ = np.zeros(n_classes, bool)
        covs = np.zeros((n_classes, n, n))
        counts = np.zeros(n_classes)
        pooled = np.zeros((n, n))
        for j in range(n_classes):
            xj = X[y == j]
            counts[j] = len(xj)
            if len(xj) == 0:
                continue
            self.seen_[j] = True
            self.means_[j] = xj.mean(axis=0)
            d = xj - self.means_[j]
            scatter = d.T @ d
            pooled += scatter
            covs[j] = scatter / max(1, len(xj) - 1)
        pooled /= max(1.0, counts.sum() - self.seen_.sum())

        self.inv_ = np.zeros_like(covs)
        self.logdet_ = np.zeros(n_classes)
        for j in range(n_classes):
            if not self.seen_[j]:
                continue
            if self.cov_type == "pooled":
                c = pooled
            elif self.cov_type == "diag":
                c = np.diag(np.diag(covs[j]))
            elif self.cov_type == "full":
                # A class with very few samples cannot support its own matrix.
                c = covs[j] if counts[j] > 2 else pooled
            else:
                raise ValueError(f"unknown cov_type {self.cov_type!r}")
            c = self._shrink(c)
            self.inv_[j] = np.linalg.inv(c)
            self.logdet_[j] = np.linalg.slogdet(c)[1]

        if self.equal_priors:
            pri = np.where(self.seen_, 1.0 / max(1, self.seen_.sum()), 1e-300)
        else:
            pri = np.maximum(counts / counts.sum(), 1e-300)
        self.logprior_ = np.log(pri)
        return self

    def decision(self, X: np.ndarray) -> np.ndarray:
        out = np.full((X.shape[0], len(self.means_)), -np.inf)
        for j in range(len(self.means_)):
            if not self.seen_[j]:
                continue
            d = X - self.means_[j]
            maha = np.einsum("ij,jk,ik->i", d, self.inv_[j], d)
            out[:, j] = self.logprior_[j] - 0.5 * self.logdet_[j] - 0.5 * maha
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.decision(X).argmax(axis=1)

    def state(self) -> dict:
        return {"means": self.means_, "seen": self.seen_, "inv": self.inv_,
                "logdet": self.logdet_, "logprior": self.logprior_,
                "cov_type": np.array(self.cov_type), "shrinkage": np.array(self.shrinkage)}

    @classmethod
    def from_state(cls, d) -> "BayesGaussianClassifier":
        c = cls(str(d["cov_type"]), float(d["shrinkage"]))
        c.means_, c.seen_ = d["means"], d["seen"].astype(bool)
        c.inv_, c.logdet_, c.logprior_ = d["inv"], d["logdet"], d["logprior"]
        return c


def group_kfold(groups: np.ndarray, k: int, seed: int = 0):
    """Yield (train_idx, val_idx) with all samples of a photo on the same side."""
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    k = max(2, min(k, len(uniq)))
    for fold in np.array_split(uniq, k):
        val = np.isin(groups, fold)
        yield np.where(~val)[0], np.where(val)[0]
