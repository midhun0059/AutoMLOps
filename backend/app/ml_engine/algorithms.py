"""All 23 ML Algorithm implementations with optional scikit-learn/XGBoost and portable NumPy/SciPy backends."""

from __future__ import annotations

import importlib.util
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import optimize, stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
HAS_XGBOOST = importlib.util.find_spec("xgboost") is not None


# ==============================================================================
# Portable NumPy / SciPy Implementations (guaranteed on Termux ARM64 & Windows)
# ==============================================================================


class PortableLogisticRegression:
    def __init__(self, C: float = 1.0, max_iter: int = 300, random_state: int = 42):
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self.classes_: np.ndarray = np.array([])
        self.coef_: np.ndarray = np.array([])
        self.intercept_: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PortableLogisticRegression":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n_samples, n_features = X.shape
        n_classes = len(self.classes_)
        if n_classes < 2:
            self.coef_ = np.zeros((1, n_features))
            self.intercept_ = np.zeros(1)
            return self

        reg = 1.0 / max(self.C, 1e-6)
        if n_classes == 2:
            w0 = np.zeros(n_features + 1)

            def loss_grad(w: np.ndarray):
                coef, b = w[:-1], w[-1]
                z = np.clip(X @ coef + b, -30, 30)
                p = 1.0 / (1.0 + np.exp(-z))
                eps = 1e-12
                loss = -np.mean(y_idx * np.log(p + eps) + (1 - y_idx) * np.log(1 - p + eps))
                loss += 0.5 * reg / max(1, n_samples) * float(np.sum(coef ** 2))
                diff = (p - y_idx) / max(1, n_samples)
                grad_w = X.T @ diff + (reg / max(1, n_samples)) * coef
                grad_b = float(np.sum(diff))
                return float(loss), np.append(grad_w, grad_b)

            res = optimize.minimize(
                loss_grad, w0, jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter}
            )
            self.coef_ = res.x[:-1].reshape(1, -1)
            self.intercept_ = np.array([res.x[-1]])
        else:
            Y_oh = np.eye(n_classes)[y_idx]
            w0 = np.zeros(n_classes * (n_features + 1))

            def loss_grad_mc(w: np.ndarray):
                W = w.reshape(n_classes, n_features + 1)
                coef, b = W[:, :-1], W[:, -1]
                logits = X @ coef.T + b
                logits -= np.max(logits, axis=1, keepdims=True)
                exp_l = np.exp(logits)
                probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
                loss = -np.mean(np.sum(Y_oh * np.log(np.clip(probs, 1e-12, 1.0)), axis=1))
                loss += 0.5 * reg / max(1, n_samples) * float(np.sum(coef ** 2))
                diff = (probs - Y_oh) / max(1, n_samples)
                grad_w = diff.T @ X + (reg / max(1, n_samples)) * coef
                grad_b = np.sum(diff, axis=0, keepdims=True).T
                grad = np.hstack([grad_w, grad_b]).ravel()
                return float(loss), grad

            res = optimize.minimize(
                loss_grad_mc, w0, jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter}
            )
            W = res.x.reshape(n_classes, n_features + 1)
            self.coef_ = W[:, :-1]
            self.intercept_ = W[:, -1]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if len(self.classes_) < 2:
            return np.ones((len(X), max(1, len(self.classes_))))
        if len(self.classes_) == 2:
            z = np.clip(X @ self.coef_[0] + self.intercept_[0], -30, 30)
            p1 = 1.0 / (1.0 + np.exp(-z))
            return np.column_stack([1.0 - p1, p1])
        logits = X @ self.coef_.T + self.intercept_
        logits -= np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(logits)
        return exp_l / np.sum(exp_l, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class _TreeNode:
    __slots__ = ("feature", "threshold", "left", "right", "value", "probs")

    def __init__(
        self,
        feature: Optional[int] = None,
        threshold: Optional[float] = None,
        left: Optional["_TreeNode"] = None,
        right: Optional["_TreeNode"] = None,
        value: Any = None,
        probs: Optional[np.ndarray] = None,
    ):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.probs = probs


class PortableDecisionTreeClassifier:
    def __init__(
        self,
        max_depth: int = 8,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: Optional[int] = None,
        criterion: str = "gini",
        random_state: int = 42,
    ):
        self.max_depth = int(max_depth) if max_depth is not None else 10
        self.min_samples_split = max(2, int(min_samples_split))
        self.min_samples_leaf = max(1, int(min_samples_leaf))
        self.max_features = max_features
        self.criterion = criterion
        self.random_state = int(random_state)
        self.classes_: np.ndarray = np.array([])
        self.tree_: Optional[_TreeNode] = None
        self.feature_importances_: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PortableDecisionTreeClassifier":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n_features = X.shape[1]
        self._importances = np.zeros(n_features, dtype=float)
        self._rng = np.random.default_rng(self.random_state)
        self._n_classes = len(self.classes_)
        self.tree_ = self._build(X, y_idx, depth=0)
        tot = float(np.sum(self._importances))
        self.feature_importances_ = self._importances / tot if tot > 0 else self._importances
        return self

    def _impurity(self, y_idx: np.ndarray) -> float:
        if len(y_idx) == 0:
            return 0.0
        counts = np.bincount(y_idx, minlength=self._n_classes)
        probs = counts / len(y_idx)
        if self.criterion == "entropy":
            nz = probs[probs > 0]
            return float(-np.sum(nz * np.log2(nz)))
        return float(1.0 - np.sum(probs ** 2))

    def _build(self, X: np.ndarray, y_idx: np.ndarray, depth: int) -> _TreeNode:
        counts = np.bincount(y_idx, minlength=self._n_classes)
        probs = counts / max(1, len(y_idx))
        pred_cls = int(np.argmax(counts))
        if (
            depth >= self.max_depth
            or len(y_idx) < self.min_samples_split
            or len(np.unique(y_idx)) <= 1
        ):
            return _TreeNode(value=pred_cls, probs=probs)

        n_samples, n_features = X.shape
        feat_indices = np.arange(n_features)
        if self.max_features is not None and self.max_features < n_features:
            feat_indices = self._rng.choice(n_features, size=self.max_features, replace=False)

        parent_imp = self._impurity(y_idx)
        best_gain = 0.0
        best_feat = None
        best_thresh = None
        best_left_mask = None

        for f in feat_indices:
            col = X[:, f]
            uniq = np.unique(col)
            if len(uniq) <= 1:
                continue
            if len(uniq) > 24:
                thresholds = np.quantile(uniq, np.linspace(0.05, 0.95, 20))
            else:
                thresholds = (uniq[:-1] + uniq[1:]) / 2.0
            for t in thresholds:
                left_mask = col <= t
                n_left = int(np.sum(left_mask))
                n_right = n_samples - n_left
                if n_left < self.min_samples_leaf or n_right < self.min_samples_leaf:
                    continue
                imp = (
                    (n_left / n_samples) * self._impurity(y_idx[left_mask])
                    + (n_right / n_samples) * self._impurity(y_idx[~left_mask])
                )
                gain = parent_imp - imp
                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(f)
                    best_thresh = float(t)
                    best_left_mask = left_mask

        if best_feat is None or best_left_mask is None:
            return _TreeNode(value=pred_cls, probs=probs)

        self._importances[best_feat] += best_gain * n_samples
        left_node = self._build(X[best_left_mask], y_idx[best_left_mask], depth + 1)
        right_node = self._build(X[~best_left_mask], y_idx[~best_left_mask], depth + 1)
        return _TreeNode(
            feature=best_feat,
            threshold=best_thresh,
            left=left_node,
            right=right_node,
            value=pred_cls,
            probs=probs,
        )

    def _predict_row(self, row: np.ndarray, node: _TreeNode) -> np.ndarray:
        while node.feature is not None:
            if row[node.feature] <= node.threshold:
                node = node.left  # type: ignore
            else:
                node = node.right  # type: ignore
        return node.probs  # type: ignore

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return np.vstack([self._predict_row(row, self.tree_) for row in X])  # type: ignore

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class PortableRandomForestClassifier:
    def __init__(
        self,
        n_estimators: int = 30,
        max_depth: int = 8,
        min_samples_split: int = 2,
        random_state: int = 42,
    ):
        self.n_estimators = max(1, int(n_estimators))
        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.random_state = int(random_state)
        self.trees_: List[PortableDecisionTreeClassifier] = []
        self.classes_: np.ndarray = np.array([])
        self.feature_importances_: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PortableRandomForestClassifier":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n_samples, n_features = X.shape
        max_feat = max(1, int(np.sqrt(n_features)))
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        imp_sum = np.zeros(n_features, dtype=float)

        for i in range(self.n_estimators):
            boot = rng.integers(0, n_samples, size=n_samples)
            tree = PortableDecisionTreeClassifier(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=max_feat,
                random_state=self.random_state + i,
            )
            tree.fit(X[boot], y_idx[boot])
            self.trees_.append(tree)
            imp_sum += tree.feature_importances_

        tot = float(np.sum(imp_sum))
        self.feature_importances_ = imp_sum / tot if tot > 0 else imp_sum
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        probs = np.zeros((len(X), len(self.classes_)), dtype=float)
        for tree in self.trees_:
            tp = tree.predict_proba(X)
            for local_i, cls_idx in enumerate(tree.classes_):
                probs[:, int(cls_idx)] += tp[:, local_i]
        return probs / max(1, len(self.trees_))

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class PortableSVC:
    """Kernelized SVM Classifier (linear / rbf / poly) via smooth hinge optimization."""

    def __init__(
        self,
        C: float = 1.0,
        kernel: str = "rbf",
        gamma: float = 0.0,
        max_iter: int = 200,
        random_state: int = 42,
    ):
        self.C = float(C)
        self.kernel = kernel
        self.gamma = float(gamma)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self.classes_: np.ndarray = np.array([])
        self.X_train_: np.ndarray = np.array([])
        self.alphas_: List[np.ndarray] = []
        self.biases_: List[float] = []
        self._gamma: float = 0.1

    def _compute_kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        if self.kernel == "linear":
            return A @ B.T
        if self.kernel == "poly":
            return (self._gamma * (A @ B.T) + 1.0) ** 3
        sq_dists = cdist(A, B, metric="sqeuclidean")
        return np.exp(-self._gamma * sq_dists)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PortableSVC":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        # Cap support basis size for fast Termux/CPU training
        if len(X) > 350:
            rng = np.random.default_rng(self.random_state)
            sub = rng.choice(len(X), size=350, replace=False)
            self.X_train_ = X[sub]
            y_sub = y_idx[sub]
        else:
            self.X_train_ = X.copy()
            y_sub = y_idx

        var = float(np.var(self.X_train_)) if self.X_train_.size else 1.0
        self._gamma = (
            self.gamma if self.gamma > 0 else 1.0 / max(1e-6, self.X_train_.shape[1] * max(var, 1e-3))
        )
        K = self._compute_kernel(self.X_train_, self.X_train_)
        n = len(self.X_train_)
        self.alphas_ = []
        self.biases_ = []

        tasks = [1] if len(self.classes_) == 2 else list(range(len(self.classes_)))
        for cls_i in tasks:
            y_bin = np.where(y_sub == cls_i, 1.0, -1.0)
            w0 = np.zeros(n + 1)

            def obj(params: np.ndarray):
                alpha, b = params[:-1], params[-1]
                margins = y_bin * (K @ alpha + b)
                hinge = np.maximum(0.0, 1.0 - margins)
                loss = 0.5 * float(alpha @ K @ alpha) + self.C * float(np.mean(hinge ** 2))
                d_hinge = -2.0 * self.C / max(1, n) * hinge * y_bin
                grad_a = K @ alpha + K.T @ d_hinge
                grad_b = float(np.sum(d_hinge))
                return loss, np.append(grad_a, grad_b)

            res = optimize.minimize(
                obj, w0, jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter}
            )
            self.alphas_.append(res.x[:-1])
            self.biases_.append(float(res.x[-1]))
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        K = self._compute_kernel(X, self.X_train_)
        cols = [K @ a + b for a, b in zip(self.alphas_, self.biases_)]
        return np.column_stack(cols)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        df = self.decision_function(X)
        if len(self.classes_) == 2:
            p1 = 1.0 / (1.0 + np.exp(-np.clip(df[:, 0] * 1.5, -30, 30)))
            return np.column_stack([1.0 - p1, p1])
        logits = np.clip(df * 1.5, -30, 30)
        logits -= np.max(logits, axis=1, keepdims=True)
        e = np.exp(logits)
        return e / np.sum(e, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class PortableKNNClassifier:
    def __init__(self, n_neighbors: int = 5, weights: str = "uniform", metric: str = "euclidean"):
        self.n_neighbors = max(1, int(n_neighbors))
        self.weights = weights
        self.metric = metric
        self.X_train_: np.ndarray = np.array([])
        self.y_idx_: np.ndarray = np.array([])
        self.classes_: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PortableKNNClassifier":
        self.X_train_ = np.asarray(X, dtype=float)
        self.classes_, self.y_idx_ = np.unique(np.asarray(y), return_inverse=True)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        k = min(self.n_neighbors, len(self.X_train_))
        dists = cdist(X, self.X_train_, metric=self.metric)
        nn_idx = np.argpartition(dists, kth=max(0, k - 1), axis=1)[:, :k]
        probs = np.zeros((len(X), len(self.classes_)), dtype=float)
        for i in range(len(X)):
            nbrs = nn_idx[i]
            labels = self.y_idx_[nbrs]
            if self.weights == "distance":
                w = 1.0 / np.maximum(dists[i, nbrs], 1e-8)
            else:
                w = np.ones(k, dtype=float)
            for lbl, wt in zip(labels, w):
                probs[i, lbl] += wt
            s = probs[i].sum()
            if s > 0:
                probs[i] /= s
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class PortableGaussianNB:
    def __init__(self, var_smoothing: float = 1e-9):
        self.var_smoothing = float(var_smoothing)
        self.classes_: np.ndarray = np.array([])
        self.class_prior_: np.ndarray = np.array([])
        self.theta_: np.ndarray = np.array([])
        self.var_: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PortableGaussianNB":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n_classes = len(self.classes_)
        n_features = X.shape[1]
        self.theta_ = np.zeros((n_classes, n_features))
        self.var_ = np.zeros((n_classes, n_features))
        self.class_prior_ = np.zeros(n_classes)
        eps = self.var_smoothing * float(np.var(X, axis=0).max() if X.size else 1.0)
        for c in range(n_classes):
            Xc = X[y_idx == c]
            self.class_prior_[c] = len(Xc) / len(X)
            self.theta_[c] = np.mean(Xc, axis=0)
            self.var_[c] = np.var(Xc, axis=0) + max(eps, 1e-9)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        jll = []
        for c in range(len(self.classes_)):
            prior = np.log(max(self.class_prior_[c], 1e-12))
            ll = -0.5 * np.sum(np.log(2.0 * np.pi * self.var_[c]))
            ll = ll - 0.5 * np.sum(((X - self.theta_[c]) ** 2) / self.var_[c], axis=1)
            jll.append(prior + ll)
        log_probs = np.column_stack(jll)
        log_probs -= np.max(log_probs, axis=1, keepdims=True)
        probs = np.exp(log_probs)
        return probs / np.sum(probs, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class PortableDecisionTreeRegressor:
    def __init__(
        self,
        max_depth: int = 8,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: Optional[int] = None,
        reg_lambda: float = 0.0,
        random_state: int = 42,
    ):
        self.max_depth = int(max_depth) if max_depth is not None else 10
        self.min_samples_split = max(2, int(min_samples_split))
        self.min_samples_leaf = max(1, int(min_samples_leaf))
        self.max_features = max_features
        self.reg_lambda = float(reg_lambda)
        self.random_state = int(random_state)
        self.tree_: Optional[_TreeNode] = None
        self.feature_importances_: np.ndarray = np.array([])

    def fit(
        self, X: np.ndarray, y: np.ndarray, sample_hessian: Optional[np.ndarray] = None
    ) -> "PortableDecisionTreeRegressor":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n_features = X.shape[1]
        self._importances = np.zeros(n_features, dtype=float)
        self._rng = np.random.default_rng(self.random_state)
        self.tree_ = self._build(X, y, sample_hessian, depth=0)
        tot = float(np.sum(self._importances))
        self.feature_importances_ = self._importances / tot if tot > 0 else self._importances
        return self

    def _leaf_value(self, y: np.ndarray, h: Optional[np.ndarray]) -> float:
        if h is not None:
            return float(np.sum(y) / (np.sum(h) + self.reg_lambda + 1e-8))
        return float(np.mean(y))

    def _build(
        self, X: np.ndarray, y: np.ndarray, h: Optional[np.ndarray], depth: int
    ) -> _TreeNode:
        val = self._leaf_value(y, h)
        if depth >= self.max_depth or len(y) < self.min_samples_split or np.var(y) < 1e-10:
            return _TreeNode(value=val)

        n_samples, n_features = X.shape
        feat_indices = np.arange(n_features)
        if self.max_features is not None and self.max_features < n_features:
            feat_indices = self._rng.choice(n_features, size=self.max_features, replace=False)

        parent_var = float(np.var(y)) * n_samples
        best_gain = 0.0
        best_feat = None
        best_thresh = None
        best_mask = None

        for f in feat_indices:
            col = X[:, f]
            uniq = np.unique(col)
            if len(uniq) <= 1:
                continue
            thresholds = (
                np.quantile(uniq, np.linspace(0.05, 0.95, 20))
                if len(uniq) > 24
                else (uniq[:-1] + uniq[1:]) / 2.0
            )
            for t in thresholds:
                mask = col <= t
                nl = int(np.sum(mask))
                nr = n_samples - nl
                if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                    continue
                err = float(np.var(y[mask])) * nl + float(np.var(y[~mask])) * nr
                gain = parent_var - err
                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(f)
                    best_thresh = float(t)
                    best_mask = mask

        if best_feat is None or best_mask is None:
            return _TreeNode(value=val)

        self._importances[best_feat] += best_gain
        left = self._build(X[best_mask], y[best_mask], h[best_mask] if h is not None else None, depth + 1)
        right = self._build(X[~best_mask], y[~best_mask], h[~best_mask] if h is not None else None, depth + 1)
        return _TreeNode(feature=best_feat, threshold=best_thresh, left=left, right=right, value=val)

    def _predict_row(self, row: np.ndarray, node: _TreeNode) -> float:
        while node.feature is not None:
            node = node.left if row[node.feature] <= node.threshold else node.right  # type: ignore
        return float(node.value)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return np.array([self._predict_row(r, self.tree_) for r in X], dtype=float)  # type: ignore


class PortableGradientBoostingClassifier:
    def __init__(
        self,
        n_estimators: int = 40,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        subsample: float = 1.0,
        reg_lambda: float = 0.0,
        colsample_bytree: float = 1.0,
        random_state: int = 42,
    ):
        self.n_estimators = max(1, int(n_estimators))
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.subsample = float(subsample)
        self.reg_lambda = float(reg_lambda)
        self.colsample_bytree = float(colsample_bytree)
        self.random_state = int(random_state)
        self.classes_: np.ndarray = np.array([])
        self.trees_: List[List[PortableDecisionTreeRegressor]] = []
        self.feature_importances_: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PortableGradientBoostingClassifier":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n_samples, n_features = X.shape
        n_classes = len(self.classes_)
        rng = np.random.default_rng(self.random_state)
        max_feat = max(1, int(round(self.colsample_bytree * n_features)))

        Y_oh = np.eye(n_classes)[y_idx]
        F = np.zeros((n_samples, n_classes), dtype=float)
        self.trees_ = []
        imp_sum = np.zeros(n_features, dtype=float)

        for m in range(self.n_estimators):
            F_shift = F - np.max(F, axis=1, keepdims=True)
            exp_f = np.exp(F_shift)
            probs = exp_f / np.sum(exp_f, axis=1, keepdims=True)

            round_trees: List[PortableDecisionTreeRegressor] = []
            if self.subsample < 1.0:
                sub = rng.choice(
                    n_samples, size=max(2, int(self.subsample * n_samples)), replace=False
                )
            else:
                sub = np.arange(n_samples)

            for k in range(n_classes):
                grad = Y_oh[:, k] - probs[:, k]
                hess = np.maximum(probs[:, k] * (1.0 - probs[:, k]), 1e-4)
                tree = PortableDecisionTreeRegressor(
                    max_depth=self.max_depth,
                    max_features=max_feat if max_feat < n_features else None,
                    reg_lambda=self.reg_lambda,
                    random_state=self.random_state + m * n_classes + k,
                )
                if self.reg_lambda > 0:
                    tree.fit(X[sub], grad[sub], sample_hessian=hess[sub])
                else:
                    tree.fit(X[sub], grad[sub])
                F[:, k] += self.learning_rate * tree.predict(X)
                round_trees.append(tree)
                imp_sum += tree.feature_importances_
            self.trees_.append(round_trees)

        tot = float(np.sum(imp_sum))
        self.feature_importances_ = imp_sum / tot if tot > 0 else imp_sum
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        n_classes = len(self.classes_)
        F = np.zeros((len(X), n_classes), dtype=float)
        for round_trees in self.trees_:
            for k, tree in enumerate(round_trees):
                F[:, k] += self.learning_rate * tree.predict(X)
        F -= np.max(F, axis=1, keepdims=True)
        e = np.exp(F)
        return e / np.sum(e, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class PortableLinearRegression:
    def __init__(self, fit_intercept: bool = True):
        self.fit_intercept = bool(fit_intercept)
        self.coef_: np.ndarray = np.array([])
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PortableLinearRegression":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if self.fit_intercept:
            Xd = np.column_stack([X, np.ones(len(X))])
            w, *_ = np.linalg.lstsq(Xd, y, rcond=None)
            self.coef_ = w[:-1]
            self.intercept_ = float(w[-1])
        else:
            w, *_ = np.linalg.lstsq(X, y, rcond=None)
            self.coef_ = w
            self.intercept_ = 0.0
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_


class PortableRidge:
    def __init__(self, alpha: float = 1.0, fit_intercept: bool = True):
        self.alpha = float(alpha)
        self.fit_intercept = bool(fit_intercept)
        self.coef_: np.ndarray = np.array([])
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PortableRidge":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if self.fit_intercept:
            x_mean = np.mean(X, axis=0)
            y_mean = float(np.mean(y))
            Xc = X - x_mean
            yc = y - y_mean
            A = Xc.T @ Xc + self.alpha * np.eye(X.shape[1])
            self.coef_ = np.linalg.solve(A, Xc.T @ yc)
            self.intercept_ = y_mean - float(x_mean @ self.coef_)
        else:
            A = X.T @ X + self.alpha * np.eye(X.shape[1])
            self.coef_ = np.linalg.solve(A, X.T @ y)
            self.intercept_ = 0.0
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_


class PortableLasso:
    def __init__(self, alpha: float = 0.1, max_iter: int = 1000, tol: float = 1e-4):
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.coef_: np.ndarray = np.array([])
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PortableLasso":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, p = X.shape
        x_mean = np.mean(X, axis=0)
        y_mean = float(np.mean(y))
        Xc = X - x_mean
        yc = y - y_mean
        w = np.zeros(p, dtype=float)
        col_norms = np.sum(Xc ** 2, axis=0)

        for _ in range(self.max_iter):
            w_old = w.copy()
            for j in range(p):
                if col_norms[j] <= 1e-12:
                    w[j] = 0.0
                    continue
                residual = yc - (Xc @ w) + Xc[:, j] * w[j]
                rho = float(Xc[:, j] @ residual)
                thresh = self.alpha * n
                if rho < -thresh:
                    w[j] = (rho + thresh) / col_norms[j]
                elif rho > thresh:
                    w[j] = (rho - thresh) / col_norms[j]
                else:
                    w[j] = 0.0
            if np.max(np.abs(w - w_old)) < self.tol:
                break
        self.coef_ = w
        self.intercept_ = y_mean - float(x_mean @ w)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_


class PortableRandomForestRegressor:
    def __init__(
        self,
        n_estimators: int = 30,
        max_depth: int = 8,
        min_samples_split: int = 2,
        random_state: int = 42,
    ):
        self.n_estimators = max(1, int(n_estimators))
        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.random_state = int(random_state)
        self.trees_: List[PortableDecisionTreeRegressor] = []
        self.feature_importances_: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PortableRandomForestRegressor":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n_samples, n_features = X.shape
        max_feat = max(1, int(np.ceil(n_features * 0.7)))
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        imp_sum = np.zeros(n_features, dtype=float)
        for i in range(self.n_estimators):
            boot = rng.integers(0, n_samples, size=n_samples)
            tree = PortableDecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=max_feat,
                random_state=self.random_state + i,
            )
            tree.fit(X[boot], y[boot])
            self.trees_.append(tree)
            imp_sum += tree.feature_importances_
        tot = float(np.sum(imp_sum))
        self.feature_importances_ = imp_sum / tot if tot > 0 else imp_sum
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        preds = np.column_stack([t.predict(X) for t in self.trees_])
        return np.mean(preds, axis=1)


class PortableSVR:
    """Kernelized epsilon-insensitive SVR solved via L-BFGS-B."""

    def __init__(
        self,
        C: float = 1.0,
        epsilon: float = 0.1,
        kernel: str = "rbf",
        gamma: float = 0.0,
        max_iter: int = 200,
        random_state: int = 42,
    ):
        self.C = float(C)
        self.epsilon = float(epsilon)
        self.kernel = kernel
        self.gamma = float(gamma)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self.X_train_: np.ndarray = np.array([])
        self.alpha_: np.ndarray = np.array([])
        self.bias_: float = 0.0
        self._gamma: float = 0.1
        self._y_scale: float = 1.0
        self._y_mean: float = 0.0

    def _compute_kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        if self.kernel == "linear":
            return A @ B.T
        if self.kernel == "poly":
            return (self._gamma * (A @ B.T) + 1.0) ** 3
        return np.exp(-self._gamma * cdist(A, B, metric="sqeuclidean"))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PortableSVR":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self._y_mean = float(np.mean(y))
        self._y_scale = max(float(np.std(y)), 1e-6)
        yn = (y - self._y_mean) / self._y_scale

        if len(X) > 350:
            rng = np.random.default_rng(self.random_state)
            sub = rng.choice(len(X), size=350, replace=False)
            self.X_train_ = X[sub]
            yn_sub = yn[sub]
        else:
            self.X_train_ = X.copy()
            yn_sub = yn

        var = float(np.var(self.X_train_)) if self.X_train_.size else 1.0
        self._gamma = (
            self.gamma if self.gamma > 0 else 1.0 / max(1e-6, self.X_train_.shape[1] * max(var, 1e-3))
        )
        K = self._compute_kernel(self.X_train_, self.X_train_)
        n = len(self.X_train_)
        eps_norm = self.epsilon / self._y_scale
        w0 = np.zeros(n + 1)

        def obj(params: np.ndarray):
            a, b = params[:-1], params[-1]
            pred = K @ a + b
            diff = pred - yn_sub
            abs_d = np.abs(diff)
            insens = np.maximum(0.0, abs_d - eps_norm)
            loss = 0.5 * float(a @ K @ a) + self.C * float(np.mean(insens ** 2))
            d_loss = 2.0 * self.C / max(1, n) * insens * np.sign(diff)
            grad_a = K @ a + K.T @ d_loss
            grad_b = float(np.sum(d_loss))
            return loss, np.append(grad_a, grad_b)

        res = optimize.minimize(
            obj, w0, jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter}
        )
        self.alpha_ = res.x[:-1]
        self.bias_ = float(res.x[-1])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        K = self._compute_kernel(np.asarray(X, dtype=float), self.X_train_)
        pred_n = K @ self.alpha_ + self.bias_
        return pred_n * self._y_scale + self._y_mean


class PortableGradientBoostingRegressor:
    def __init__(
        self,
        n_estimators: int = 50,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        subsample: float = 1.0,
        reg_lambda: float = 0.0,
        colsample_bytree: float = 1.0,
        random_state: int = 42,
    ):
        self.n_estimators = max(1, int(n_estimators))
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.subsample = float(subsample)
        self.reg_lambda = float(reg_lambda)
        self.colsample_bytree = float(colsample_bytree)
        self.random_state = int(random_state)
        self.init_pred_: float = 0.0
        self.trees_: List[PortableDecisionTreeRegressor] = []
        self.feature_importances_: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PortableGradientBoostingRegressor":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n_samples, n_features = X.shape
        rng = np.random.default_rng(self.random_state)
        max_feat = max(1, int(round(self.colsample_bytree * n_features)))
        self.init_pred_ = float(np.mean(y))
        pred = np.full(n_samples, self.init_pred_, dtype=float)
        self.trees_ = []
        imp_sum = np.zeros(n_features, dtype=float)

        for m in range(self.n_estimators):
            residual = y - pred
            sub = (
                rng.choice(n_samples, size=max(2, int(self.subsample * n_samples)), replace=False)
                if self.subsample < 1.0
                else np.arange(n_samples)
            )
            tree = PortableDecisionTreeRegressor(
                max_depth=self.max_depth,
                max_features=max_feat if max_feat < n_features else None,
                reg_lambda=self.reg_lambda,
                random_state=self.random_state + m,
            )
            if self.reg_lambda > 0:
                tree.fit(X[sub], residual[sub], sample_hessian=np.ones(len(sub)))
            else:
                tree.fit(X[sub], residual[sub])
            pred += self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
            imp_sum += tree.feature_importances_

        tot = float(np.sum(imp_sum))
        self.feature_importances_ = imp_sum / tot if tot > 0 else imp_sum
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        pred = np.full(len(X), self.init_pred_, dtype=float)
        for tree in self.trees_:
            pred += self.learning_rate * tree.predict(X)
        return pred


class PortableKMeans:
    def __init__(self, n_clusters: int = 3, max_iter: int = 100, random_state: int = 42):
        self.n_clusters = max(2, int(n_clusters))
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self.cluster_centers_: np.ndarray = np.array([])
        self.labels_: np.ndarray = np.array([])
        self.inertia_: float = 0.0

    def fit(self, X: np.ndarray) -> "PortableKMeans":
        X = np.asarray(X, dtype=float)
        n = len(X)
        k = min(self.n_clusters, n)
        rng = np.random.default_rng(self.random_state)

        # K-Means++ initialization
        centers = [X[int(rng.integers(0, n))]]
        for _ in range(1, k):
            d2 = np.min(cdist(X, np.array(centers), metric="sqeuclidean"), axis=1)
            probs = d2 / max(float(np.sum(d2)), 1e-12)
            centers.append(X[int(rng.choice(n, p=probs))])
        centers_arr = np.array(centers, dtype=float)

        labels = np.zeros(n, dtype=int)
        for _ in range(self.max_iter):
            dists = cdist(X, centers_arr, metric="sqeuclidean")
            new_labels = np.argmin(dists, axis=1)
            new_centers = np.array(
                [
                    X[new_labels == c].mean(axis=0) if np.any(new_labels == c) else centers_arr[c]
                    for c in range(k)
                ]
            )
            if np.array_equal(new_labels, labels) and np.allclose(new_centers, centers_arr):
                centers_arr = new_centers
                labels = new_labels
                break
            centers_arr = new_centers
            labels = new_labels

        self.cluster_centers_ = centers_arr
        self.labels_ = labels
        self.inertia_ = float(
            np.sum(np.min(cdist(X, centers_arr, metric="sqeuclidean"), axis=1))
        )
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.labels_

    def predict(self, X: np.ndarray) -> np.ndarray:
        dists = cdist(np.asarray(X, dtype=float), self.cluster_centers_, metric="euclidean")
        return np.argmin(dists, axis=1)


class PortableDBSCAN:
    def __init__(self, eps: float = 0.8, min_samples: int = 5):
        self.eps = float(eps)
        self.min_samples = max(2, int(min_samples))
        self.labels_: np.ndarray = np.array([])
        self.core_samples_: np.ndarray = np.array([])
        self.core_labels_: np.ndarray = np.array([])

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        n = len(X)
        dists = cdist(X, X, metric="euclidean")
        labels = np.full(n, -1, dtype=int)
        visited = np.zeros(n, dtype=bool)
        core_mask = np.zeros(n, dtype=bool)
        cluster_id = 0

        for i in range(n):
            if visited[i]:
                continue
            visited[i] = True
            neighbors = list(np.where(dists[i] <= self.eps)[0])
            if len(neighbors) < self.min_samples:
                continue
            core_mask[i] = True
            labels[i] = cluster_id
            queue = list(neighbors)
            idx = 0
            while idx < len(queue):
                pt = queue[idx]
                idx += 1
                if not visited[pt]:
                    visited[pt] = True
                    pt_nbrs = list(np.where(dists[pt] <= self.eps)[0])
                    if len(pt_nbrs) >= self.min_samples:
                        core_mask[pt] = True
                        for nb in pt_nbrs:
                            if nb not in queue:
                                queue.append(nb)
                if labels[pt] == -1:
                    labels[pt] = cluster_id
            cluster_id += 1

        self.labels_ = labels
        self.core_samples_ = X[core_mask]
        self.core_labels_ = labels[core_mask]
        return labels

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if len(self.core_samples_) == 0:
            return np.full(len(X), -1, dtype=int)
        dists = cdist(X, self.core_samples_, metric="euclidean")
        nearest = np.argmin(dists, axis=1)
        min_d = dists[np.arange(len(X)), nearest]
        return np.where(min_d <= self.eps, self.core_labels_[nearest], -1)


class PortableAgglomerativeClustering:
    def __init__(self, n_clusters: int = 3, linkage_method: str = "ward"):
        self.n_clusters = max(2, int(n_clusters))
        self.linkage_method = linkage_method
        self.labels_: np.ndarray = np.array([])
        self.cluster_centers_: np.ndarray = np.array([])

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if len(X) <= 1:
            self.labels_ = np.zeros(len(X), dtype=int)
            self.cluster_centers_ = X.copy()
            return self.labels_
        Z = linkage(X, method=self.linkage_method)
        raw = fcluster(Z, t=min(self.n_clusters, len(X)), criterion="maxclust") - 1
        self.labels_ = raw.astype(int)
        unique = np.unique(self.labels_)
        self.cluster_centers_ = np.array([X[self.labels_ == c].mean(axis=0) for c in unique])
        return self.labels_

    def predict(self, X: np.ndarray) -> np.ndarray:
        dists = cdist(np.asarray(X, dtype=float), self.cluster_centers_, metric="euclidean")
        return np.argmin(dists, axis=1)


class PortableMeanShift:
    def __init__(self, bandwidth: float = 0.0, max_iter: int = 100):
        self.bandwidth = float(bandwidth)
        self.max_iter = int(max_iter)
        self.cluster_centers_: np.ndarray = np.array([])
        self.labels_: np.ndarray = np.array([])

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        n = len(X)
        bw = self.bandwidth
        if bw <= 0:
            dists = cdist(X[: min(n, 200)], X[: min(n, 200)], metric="euclidean")
            nz = dists[dists > 0]
            bw = float(np.quantile(nz, 0.25)) if len(nz) > 0 else 1.0
            bw = max(bw, 1e-3)

        seeds = X.copy()
        for _ in range(self.max_iter):
            sq_d = cdist(seeds, X, metric="sqeuclidean")
            weights = np.exp(-0.5 * sq_d / (bw ** 2))
            denom = np.maximum(np.sum(weights, axis=1, keepdims=True), 1e-12)
            new_seeds = (weights @ X) / denom
            if np.max(np.linalg.norm(new_seeds - seeds, axis=1)) < 1e-3 * bw:
                seeds = new_seeds
                break
            seeds = new_seeds

        # Merge converged modes within bandwidth / 2
        centers: List[np.ndarray] = []
        for s in seeds:
            if not centers:
                centers.append(s)
            else:
                d = np.linalg.norm(np.array(centers) - s, axis=1)
                if np.min(d) > bw * 0.5:
                    centers.append(s)

        self.cluster_centers_ = np.array(centers, dtype=float)
        self.labels_ = self.predict(X)
        return self.labels_

    def predict(self, X: np.ndarray) -> np.ndarray:
        dists = cdist(np.asarray(X, dtype=float), self.cluster_centers_, metric="euclidean")
        return np.argmin(dists, axis=1)


class PortablePCA:
    def __init__(self, n_components: int = 2):
        self.n_components = max(1, int(n_components))
        self.mean_: np.ndarray = np.array([])
        self.components_: np.ndarray = np.array([])
        self.explained_variance_: np.ndarray = np.array([])
        self.explained_variance_ratio_: np.ndarray = np.array([])

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        self.mean_ = np.mean(X, axis=0)
        Xc = X - self.mean_
        _, s, vt = np.linalg.svd(Xc, full_matrices=False)
        k = min(self.n_components, vt.shape[0])
        self.components_ = vt[:k]
        ev = (s ** 2) / max(1, len(X) - 1)
        tot = max(float(np.sum(ev)), 1e-12)
        self.explained_variance_ = ev[:k]
        self.explained_variance_ratio_ = ev[:k] / tot
        return Xc @ self.components_.T

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xc = np.asarray(X, dtype=float) - self.mean_
        return Xc @ self.components_.T

    def inverse_transform(self, X_red: np.ndarray) -> np.ndarray:
        return np.asarray(X_red, dtype=float) @ self.components_ + self.mean_


class PortableTruncatedSVD:
    def __init__(self, n_components: int = 2):
        self.n_components = max(1, int(n_components))
        self.components_: np.ndarray = np.array([])
        self.explained_variance_: np.ndarray = np.array([])
        self.explained_variance_ratio_: np.ndarray = np.array([])

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        _, s, vt = np.linalg.svd(X, full_matrices=False)
        k = min(self.n_components, vt.shape[0])
        self.components_ = vt[:k]
        X_red = X @ self.components_.T
        var_red = np.var(X_red, axis=0)
        tot_var = max(float(np.sum(np.var(X, axis=0))), 1e-12)
        self.explained_variance_ = var_red
        self.explained_variance_ratio_ = var_red / tot_var
        return X_red

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float) @ self.components_.T

    def inverse_transform(self, X_red: np.ndarray) -> np.ndarray:
        return np.asarray(X_red, dtype=float) @ self.components_


class PortableSelectKBest:
    def __init__(self, k: int = 3, score_func: str = "auto"):
        self.k = max(1, int(k))
        self.score_func = score_func
        self.scores_: np.ndarray = np.array([])
        self.pvalues_: np.ndarray = np.array([])
        self.selected_indices_: List[int] = []

    def fit_transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        n_samples, n_features = X.shape
        scores = np.zeros(n_features, dtype=float)
        pvalues = np.ones(n_features, dtype=float)

        if y is None:
            # Variance fallback when no target is supplied
            scores = np.var(X, axis=0)
            pvalues = np.zeros(n_features, dtype=float)
        else:
            y_arr = np.asarray(y)
            use_classif = self.score_func == "f_classif" or (
                self.score_func == "auto"
                and (not np.issubdtype(y_arr.dtype, np.number) or len(np.unique(y_arr)) <= 15)
            )
            if use_classif:
                classes = np.unique(y_arr)
                for j in range(n_features):
                    groups = [X[y_arr == c, j] for c in classes if np.sum(y_arr == c) > 0]
                    if len(groups) >= 2:
                        f_stat, p_val = stats.f_oneway(*groups)
                        scores[j] = float(f_stat) if np.isfinite(f_stat) else 0.0
                        pvalues[j] = float(p_val) if np.isfinite(p_val) else 1.0
            else:
                yf = y_arr.astype(float)
                for j in range(n_features):
                    if np.std(X[:, j]) < 1e-12 or np.std(yf) < 1e-12:
                        continue
                    r, p_val = stats.pearsonr(X[:, j], yf)
                    r2 = min(0.999999, float(r) ** 2)
                    f_stat = (r2 / (1.0 - r2)) * max(1, n_samples - 2)
                    scores[j] = float(f_stat) if np.isfinite(f_stat) else 0.0
                    pvalues[j] = float(p_val) if np.isfinite(p_val) else 1.0

        self.scores_ = scores
        self.pvalues_ = pvalues
        k_eff = min(self.k, n_features)
        self.selected_indices_ = sorted(
            np.argsort(scores)[::-1][:k_eff].tolist()
        )
        return self.transform(X)

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return X[:, self.selected_indices_]


# ==============================================================================
# Unified Algorithm Catalog (ALL 23 Algorithms)
# ==============================================================================

ALGORITHM_CATALOG: List[Dict[str, Any]] = [
    # Classification (1-8)
    {
        "key": "logistic_regression",
        "name": "Logistic Regression",
        "task_type": "classification",
        "description": "Linear probabilistic classifier with L2 regularization.",
        "requires_target": True,
        "hyperparameters": [
            {"name": "C", "type": "float", "default": 1.0, "min": 0.01, "max": 100.0, "description": "Inverse regularization strength"},
            {"name": "max_iter", "type": "int", "default": 300, "min": 50, "max": 2000, "description": "Max optimization iterations"},
        ],
    },
    {
        "key": "decision_tree_classifier",
        "name": "Decision Tree Classifier",
        "task_type": "classification",
        "description": "Interpretable CART decision tree splitting on Gini/Entropy.",
        "requires_target": True,
        "hyperparameters": [
            {"name": "max_depth", "type": "int", "default": 8, "min": 1, "max": 30, "description": "Maximum tree depth"},
            {"name": "min_samples_split", "type": "int", "default": 2, "min": 2, "max": 50, "description": "Minimum samples to split node"},
            {"name": "criterion", "type": "select", "default": "gini", "options": ["gini", "entropy"], "description": "Split impurity criterion"},
        ],
    },
    {
        "key": "random_forest_classifier",
        "name": "Random Forest Classifier",
        "task_type": "classification",
        "description": "Bagged ensemble of randomized decision trees.",
        "requires_target": True,
        "hyperparameters": [
            {"name": "n_estimators", "type": "int", "default": 30, "min": 5, "max": 300, "description": "Number of trees"},
            {"name": "max_depth", "type": "int", "default": 8, "min": 1, "max": 30, "description": "Max depth per tree"},
            {"name": "min_samples_split", "type": "int", "default": 2, "min": 2, "max": 30, "description": "Min samples to split"},
        ],
    },
    {
        "key": "svm",
        "name": "SVM",
        "task_type": "classification",
        "description": "Support Vector Machine classifier with Linear/RBF/Poly kernels.",
        "requires_target": True,
        "hyperparameters": [
            {"name": "C", "type": "float", "default": 1.0, "min": 0.01, "max": 100.0, "description": "Margin regularization parameter"},
            {"name": "kernel", "type": "select", "default": "rbf", "options": ["rbf", "linear", "poly"], "description": "Kernel function"},
        ],
    },
    {
        "key": "knn",
        "name": "KNN",
        "task_type": "classification",
        "description": "K-Nearest Neighbors distance-based classifier.",
        "requires_target": True,
        "hyperparameters": [
            {"name": "n_neighbors", "type": "int", "default": 5, "min": 1, "max": 50, "description": "Number of neighbors"},
            {"name": "weights", "type": "select", "default": "uniform", "options": ["uniform", "distance"], "description": "Neighbor weighting"},
        ],
    },
    {
        "key": "naive_bayes",
        "name": "Naive Bayes",
        "task_type": "classification",
        "description": "Gaussian Naive Bayes probabilistic classifier.",
        "requires_target": True,
        "hyperparameters": [
            {"name": "var_smoothing", "type": "float", "default": 1e-9, "min": 1e-12, "max": 1e-2, "description": "Variance smoothing factor"},
        ],
    },
    {
        "key": "gradient_boosting_classifier",
        "name": "Gradient Boosting Classifier",
        "task_type": "classification",
        "description": "Stagewise gradient boosted decision trees for classification.",
        "requires_target": True,
        "hyperparameters": [
            {"name": "n_estimators", "type": "int", "default": 40, "min": 5, "max": 300, "description": "Boosting stages"},
            {"name": "learning_rate", "type": "float", "default": 0.1, "min": 0.01, "max": 1.0, "description": "Shrinkage learning rate"},
            {"name": "max_depth", "type": "int", "default": 3, "min": 1, "max": 10, "description": "Tree depth"},
            {"name": "subsample", "type": "float", "default": 1.0, "min": 0.3, "max": 1.0, "description": "Row subsample fraction"},
        ],
    },
    {
        "key": "xgboost_classifier",
        "name": "XGBoost Classifier",
        "task_type": "classification",
        "description": "Regularized second-order gradient boosted trees (native XGBoost or portable Newton fallback).",
        "requires_target": True,
        "hyperparameters": [
            {"name": "n_estimators", "type": "int", "default": 50, "min": 5, "max": 300, "description": "Boosting rounds"},
            {"name": "learning_rate", "type": "float", "default": 0.1, "min": 0.01, "max": 1.0, "description": "Step size shrinkage"},
            {"name": "max_depth", "type": "int", "default": 4, "min": 1, "max": 12, "description": "Max tree depth"},
            {"name": "reg_lambda", "type": "float", "default": 1.0, "min": 0.0, "max": 50.0, "description": "L2 leaf regularization"},
        ],
    },
    # Regression (9-16)
    {
        "key": "linear_regression",
        "name": "Linear Regression",
        "task_type": "regression",
        "description": "Ordinary Least Squares linear regression.",
        "requires_target": True,
        "hyperparameters": [
            {"name": "fit_intercept", "type": "bool", "default": True, "description": "Fit intercept term"},
        ],
    },
    {
        "key": "decision_tree_regressor",
        "name": "Decision Tree Regressor",
        "task_type": "regression",
        "description": "CART regression tree minimizing variance.",
        "requires_target": True,
        "hyperparameters": [
            {"name": "max_depth", "type": "int", "default": 8, "min": 1, "max": 30, "description": "Maximum tree depth"},
            {"name": "min_samples_split", "type": "int", "default": 2, "min": 2, "max": 50, "description": "Min samples to split"},
        ],
    },
    {
        "key": "random_forest_regressor",
        "name": "Random Forest Regressor",
        "task_type": "regression",
        "description": "Bagged ensemble of regression decision trees.",
        "requires_target": True,
        "hyperparameters": [
            {"name": "n_estimators", "type": "int", "default": 30, "min": 5, "max": 300, "description": "Number of trees"},
            {"name": "max_depth", "type": "int", "default": 8, "min": 1, "max": 30, "description": "Max depth per tree"},
        ],
    },
    {
        "key": "svr",
        "name": "SVR",
        "task_type": "regression",
        "description": "Support Vector Regression with epsilon-insensitive loss.",
        "requires_target": True,
        "hyperparameters": [
            {"name": "C", "type": "float", "default": 1.0, "min": 0.01, "max": 100.0, "description": "Regularization parameter"},
            {"name": "epsilon", "type": "float", "default": 0.1, "min": 0.001, "max": 5.0, "description": "Epsilon tube width"},
            {"name": "kernel", "type": "select", "default": "rbf", "options": ["rbf", "linear", "poly"], "description": "Kernel function"},
        ],
    },
    {
        "key": "ridge",
        "name": "Ridge",
        "task_type": "regression",
        "description": "L2-regularized linear regression.",
        "requires_target": True,
        "hyperparameters": [
            {"name": "alpha", "type": "float", "default": 1.0, "min": 0.001, "max": 1000.0, "description": "L2 penalty weight"},
        ],
    },
    {
        "key": "lasso",
        "name": "Lasso",
        "task_type": "regression",
        "description": "L1-regularized sparse linear regression.",
        "requires_target": True,
        "hyperparameters": [
            {"name": "alpha", "type": "float", "default": 0.1, "min": 0.0001, "max": 100.0, "description": "L1 penalty weight"},
            {"name": "max_iter", "type": "int", "default": 1000, "min": 100, "max": 10000, "description": "Max coordinate descent iterations"},
        ],
    },
    {
        "key": "gradient_boosting_regressor",
        "name": "Gradient Boosting Regressor",
        "task_type": "regression",
        "description": "Stagewise gradient boosted regression trees.",
        "requires_target": True,
        "hyperparameters": [
            {"name": "n_estimators", "type": "int", "default": 50, "min": 5, "max": 300, "description": "Boosting stages"},
            {"name": "learning_rate", "type": "float", "default": 0.1, "min": 0.01, "max": 1.0, "description": "Learning rate"},
            {"name": "max_depth", "type": "int", "default": 3, "min": 1, "max": 10, "description": "Tree depth"},
        ],
    },
    {
        "key": "xgboost_regressor",
        "name": "XGBoost Regressor",
        "task_type": "regression",
        "description": "Second-order regularized boosted trees for regression (native XGBoost or portable Newton fallback).",
        "requires_target": True,
        "hyperparameters": [
            {"name": "n_estimators", "type": "int", "default": 50, "min": 5, "max": 300, "description": "Boosting rounds"},
            {"name": "learning_rate", "type": "float", "default": 0.1, "min": 0.01, "max": 1.0, "description": "Learning rate"},
            {"name": "max_depth", "type": "int", "default": 4, "min": 1, "max": 12, "description": "Max tree depth"},
            {"name": "reg_lambda", "type": "float", "default": 1.0, "min": 0.0, "max": 50.0, "description": "L2 regularization"},
        ],
    },
    # Clustering (17-20)
    {
        "key": "kmeans",
        "name": "K-Means",
        "task_type": "clustering",
        "description": "Centroid-based clustering with K-Means++ initialization.",
        "requires_target": False,
        "hyperparameters": [
            {"name": "n_clusters", "type": "int", "default": 3, "min": 2, "max": 20, "description": "Number of clusters"},
            {"name": "max_iter", "type": "int", "default": 100, "min": 10, "max": 500, "description": "Max Lloyd iterations"},
        ],
    },
    {
        "key": "dbscan",
        "name": "DBSCAN",
        "task_type": "clustering",
        "description": "Density-based spatial clustering with noise detection.",
        "requires_target": False,
        "hyperparameters": [
            {"name": "eps", "type": "float", "default": 0.8, "min": 0.05, "max": 10.0, "description": "Neighborhood radius"},
            {"name": "min_samples", "type": "int", "default": 5, "min": 2, "max": 50, "description": "Core point min neighbors"},
        ],
    },
    {
        "key": "agglomerative_clustering",
        "name": "Agglomerative Clustering",
        "task_type": "clustering",
        "description": "Hierarchical bottom-up clustering via SciPy/sklearn linkage.",
        "requires_target": False,
        "hyperparameters": [
            {"name": "n_clusters", "type": "int", "default": 3, "min": 2, "max": 20, "description": "Target cluster count"},
            {"name": "linkage", "type": "select", "default": "ward", "options": ["ward", "complete", "average", "single"], "description": "Linkage criterion"},
        ],
    },
    {
        "key": "mean_shift",
        "name": "Mean Shift",
        "task_type": "clustering",
        "description": "Kernel density mode-seeking clustering.",
        "requires_target": False,
        "hyperparameters": [
            {"name": "bandwidth", "type": "float", "default": 0.0, "min": 0.0, "max": 20.0, "description": "Kernel bandwidth (0 = auto)"},
        ],
    },
    # Dimensionality Reduction (21-22)
    {
        "key": "pca",
        "name": "PCA",
        "task_type": "dimensionality_reduction",
        "description": "Principal Component Analysis orthogonal variance projection.",
        "requires_target": False,
        "hyperparameters": [
            {"name": "n_components", "type": "int", "default": 2, "min": 1, "max": 50, "description": "Target dimensions"},
        ],
    },
    {
        "key": "truncated_svd",
        "name": "Truncated SVD",
        "task_type": "dimensionality_reduction",
        "description": "Singular Value Decomposition without mean-centering.",
        "requires_target": False,
        "hyperparameters": [
            {"name": "n_components", "type": "int", "default": 2, "min": 1, "max": 50, "description": "Target dimensions"},
        ],
    },
    # Feature Selection (23)
    {
        "key": "select_k_best",
        "name": "SelectKBest",
        "task_type": "feature_selection",
        "description": "Univariate statistical feature selector with F-score and p-values.",
        "requires_target": False,
        "hyperparameters": [
            {"name": "k", "type": "int", "default": 3, "min": 1, "max": 100, "description": "Top K features to retain"},
            {"name": "score_func", "type": "select", "default": "auto", "options": ["auto", "f_classif", "f_regression"], "description": "Statistical test"},
        ],
    },
]

ALGORITHM_MAP: Dict[str, Dict[str, Any]] = {a["key"]: a for a in ALGORITHM_CATALOG}


def _resolve_engine_info(key: str) -> Tuple[str, bool, str]:
    """Return (engine_name, available, note) for each algorithm."""
    if key in {"xgboost_classifier", "xgboost_regressor"}:
        if HAS_XGBOOST:
            return "xgboost", True, "Native xgboost installed"
        return "portable_numpy_scipy", True, "xgboost unavailable on runtime; using portable Newton second-order boosted trees"
    if HAS_SKLEARN:
        return "scikit-learn", True, "Native scikit-learn installed"
    return "portable_numpy_scipy", True, "scikit-learn unavailable on runtime; using portable NumPy/SciPy implementation"


def list_algorithms() -> List[Dict[str, Any]]:
    result = []
    for algo in ALGORITHM_CATALOG:
        engine, available, note = _resolve_engine_info(algo["key"])
        item = dict(algo)
        item["engine"] = engine
        item["available"] = available
        item["availability_note"] = note
        result.append(item)
    return result


def get_algorithm_availability() -> Dict[str, Any]:
    algos = list_algorithms()
    return {
        "native_sklearn_available": HAS_SKLEARN,
        "native_xgboost_available": HAS_XGBOOST,
        "total_algorithms": len(algos),
        "available_count": sum(1 for a in algos if a["available"]),
        "algorithms": algos,
    }


def instantiate_algorithm(
    key: str,
    hyperparameters: Optional[Dict[str, Any]] = None,
    random_seed: int = 42,
    n_features: int = 2,
) -> Tuple[Any, Dict[str, Any], str]:
    """Instantiate one of the 23 algorithms, preferring native sklearn/xgboost if installed."""
    if key not in ALGORITHM_MAP:
        raise ValueError(f"Unknown algorithm key: {key}")
    meta = ALGORITHM_MAP[key]
    raw_hp = hyperparameters or {}
    hp: Dict[str, Any] = {}
    for spec in meta["hyperparameters"]:
        name = spec["name"]
        val = raw_hp.get(name, spec["default"])
        if spec["type"] == "int":
            val = int(val)
        elif spec["type"] == "float":
            val = float(val)
        elif spec["type"] == "bool":
            val = bool(val)
        else:
            val = str(val)
        hp[name] = val

    # Clamp dimensionality/feature hyperparameters to n_features safely
    if "n_components" in hp:
        hp["n_components"] = max(1, min(hp["n_components"], max(1, n_features)))
    if key == "select_k_best" and "k" in hp:
        hp["k"] = max(1, min(hp["k"], max(1, n_features)))

    # Optional native XGBoost
    if key in {"xgboost_classifier", "xgboost_regressor"} and HAS_XGBOOST:
        import xgboost as xgb  # type: ignore

        if key == "xgboost_classifier":
            est = xgb.XGBClassifier(
                n_estimators=hp["n_estimators"],
                learning_rate=hp["learning_rate"],
                max_depth=hp["max_depth"],
                reg_lambda=hp["reg_lambda"],
                random_state=random_seed,
                eval_metric="logloss",
            )
        else:
            est = xgb.XGBRegressor(
                n_estimators=hp["n_estimators"],
                learning_rate=hp["learning_rate"],
                max_depth=hp["max_depth"],
                reg_lambda=hp["reg_lambda"],
                random_state=random_seed,
            )
        return est, hp, "xgboost"

    # Optional native scikit-learn
    if HAS_SKLEARN and key not in {"xgboost_classifier", "xgboost_regressor"}:
        est = _instantiate_sklearn(key, hp, random_seed)
        if est is not None:
            return est, hp, "scikit-learn"

    # Portable NumPy/SciPy implementation for ALL 23 algorithms
    est = _instantiate_portable(key, hp, random_seed)
    return est, hp, "portable_numpy_scipy"


def _instantiate_sklearn(key: str, hp: Dict[str, Any], seed: int) -> Any:
    from sklearn import cluster, decomposition, ensemble, feature_selection, linear_model, naive_bayes, neighbors, svm, tree  # type: ignore

    mapping = {
        "logistic_regression": lambda: linear_model.LogisticRegression(C=hp["C"], max_iter=hp["max_iter"], random_state=seed),
        "decision_tree_classifier": lambda: tree.DecisionTreeClassifier(max_depth=hp["max_depth"], min_samples_split=hp["min_samples_split"], criterion=hp["criterion"], random_state=seed),
        "random_forest_classifier": lambda: ensemble.RandomForestClassifier(n_estimators=hp["n_estimators"], max_depth=hp["max_depth"], min_samples_split=hp["min_samples_split"], random_state=seed),
        "svm": lambda: svm.SVC(C=hp["C"], kernel=hp["kernel"], probability=True, random_state=seed),
        "knn": lambda: neighbors.KNeighborsClassifier(n_neighbors=hp["n_neighbors"], weights=hp["weights"]),
        "naive_bayes": lambda: naive_bayes.GaussianNB(var_smoothing=hp["var_smoothing"]),
        "gradient_boosting_classifier": lambda: ensemble.GradientBoostingClassifier(n_estimators=hp["n_estimators"], learning_rate=hp["learning_rate"], max_depth=hp["max_depth"], subsample=hp["subsample"], random_state=seed),
        "linear_regression": lambda: linear_model.LinearRegression(fit_intercept=hp["fit_intercept"]),
        "decision_tree_regressor": lambda: tree.DecisionTreeRegressor(max_depth=hp["max_depth"], min_samples_split=hp["min_samples_split"], random_state=seed),
        "random_forest_regressor": lambda: ensemble.RandomForestRegressor(n_estimators=hp["n_estimators"], max_depth=hp["max_depth"], random_state=seed),
        "svr": lambda: svm.SVR(C=hp["C"], epsilon=hp["epsilon"], kernel=hp["kernel"]),
        "ridge": lambda: linear_model.Ridge(alpha=hp["alpha"], random_state=seed),
        "lasso": lambda: linear_model.Lasso(alpha=hp["alpha"], max_iter=hp["max_iter"], random_state=seed),
        "gradient_boosting_regressor": lambda: ensemble.GradientBoostingRegressor(n_estimators=hp["n_estimators"], learning_rate=hp["learning_rate"], max_depth=hp["max_depth"], random_state=seed),
        "kmeans": lambda: cluster.KMeans(n_clusters=hp["n_clusters"], max_iter=hp["max_iter"], random_state=seed, n_init="auto"),
        "dbscan": lambda: cluster.DBSCAN(eps=hp["eps"], min_samples=hp["min_samples"]),
        "agglomerative_clustering": lambda: cluster.AgglomerativeClustering(n_clusters=hp["n_clusters"], linkage=hp["linkage"]),
        "mean_shift": lambda: cluster.MeanShift(bandwidth=hp["bandwidth"] if hp["bandwidth"] > 0 else None),
        "pca": lambda: decomposition.PCA(n_components=hp["n_components"], random_state=seed),
        "truncated_svd": lambda: decomposition.TruncatedSVD(n_components=hp["n_components"], random_state=seed),
        "select_k_best": lambda: feature_selection.SelectKBest(
            score_func=feature_selection.f_regression if hp["score_func"] == "f_regression" else feature_selection.f_classif,
            k=hp["k"],
        ),
    }
    factory = mapping.get(key)
    return factory() if factory else None


def _instantiate_portable(key: str, hp: Dict[str, Any], seed: int) -> Any:
    mapping = {
        "logistic_regression": lambda: PortableLogisticRegression(C=hp["C"], max_iter=hp["max_iter"], random_state=seed),
        "decision_tree_classifier": lambda: PortableDecisionTreeClassifier(max_depth=hp["max_depth"], min_samples_split=hp["min_samples_split"], criterion=hp["criterion"], random_state=seed),
        "random_forest_classifier": lambda: PortableRandomForestClassifier(n_estimators=hp["n_estimators"], max_depth=hp["max_depth"], min_samples_split=hp["min_samples_split"], random_state=seed),
        "svm": lambda: PortableSVC(C=hp["C"], kernel=hp["kernel"], random_state=seed),
        "knn": lambda: PortableKNNClassifier(n_neighbors=hp["n_neighbors"], weights=hp["weights"]),
        "naive_bayes": lambda: PortableGaussianNB(var_smoothing=hp["var_smoothing"]),
        "gradient_boosting_classifier": lambda: PortableGradientBoostingClassifier(n_estimators=hp["n_estimators"], learning_rate=hp["learning_rate"], max_depth=hp["max_depth"], subsample=hp["subsample"], random_state=seed),
        "xgboost_classifier": lambda: PortableGradientBoostingClassifier(n_estimators=hp["n_estimators"], learning_rate=hp["learning_rate"], max_depth=hp["max_depth"], reg_lambda=hp["reg_lambda"], colsample_bytree=0.85, random_state=seed),
        "linear_regression": lambda: PortableLinearRegression(fit_intercept=hp["fit_intercept"]),
        "decision_tree_regressor": lambda: PortableDecisionTreeRegressor(max_depth=hp["max_depth"], min_samples_split=hp["min_samples_split"], random_state=seed),
        "random_forest_regressor": lambda: PortableRandomForestRegressor(n_estimators=hp["n_estimators"], max_depth=hp["max_depth"], random_state=seed),
        "svr": lambda: PortableSVR(C=hp["C"], epsilon=hp["epsilon"], kernel=hp["kernel"], random_state=seed),
        "ridge": lambda: PortableRidge(alpha=hp["alpha"]),
        "lasso": lambda: PortableLasso(alpha=hp["alpha"], max_iter=hp["max_iter"]),
        "gradient_boosting_regressor": lambda: PortableGradientBoostingRegressor(n_estimators=hp["n_estimators"], learning_rate=hp["learning_rate"], max_depth=hp["max_depth"], random_state=seed),
        "xgboost_regressor": lambda: PortableGradientBoostingRegressor(n_estimators=hp["n_estimators"], learning_rate=hp["learning_rate"], max_depth=hp["max_depth"], reg_lambda=hp["reg_lambda"], colsample_bytree=0.85, random_state=seed),
        "kmeans": lambda: PortableKMeans(n_clusters=hp["n_clusters"], max_iter=hp["max_iter"], random_state=seed),
        "dbscan": lambda: PortableDBSCAN(eps=hp["eps"], min_samples=hp["min_samples"]),
        "agglomerative_clustering": lambda: PortableAgglomerativeClustering(n_clusters=hp["n_clusters"], linkage_method=hp["linkage"]),
        "mean_shift": lambda: PortableMeanShift(bandwidth=hp["bandwidth"]),
        "pca": lambda: PortablePCA(n_components=hp["n_components"]),
        "truncated_svd": lambda: PortableTruncatedSVD(n_components=hp["n_components"]),
        "select_k_best": lambda: PortableSelectKBest(k=hp["k"], score_func=hp["score_func"]),
    }
    return mapping[key]()
