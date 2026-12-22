"""Reproducible solution for the Logistic Regression assignment (Wine data)."""
from __future__ import annotations

import json
import csv
from pathlib import Path

import numpy as np
try:  # Normal path. This environment may block compiled SciPy/Sklearn DLLs.
    import pandas as pd
    import sklearn
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    SKLEARN_AVAILABLE = True
except (ImportError, OSError):
    SKLEARN_AVAILABLE = False

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/wine.data"
OUT = ROOT / "outputs"
FEATURES = ["alcohol", "malic_acid", "ash", "alcalinity_of_ash", "magnesium",
            "total_phenols", "flavanoids", "nonflavanoid_phenols", "proanthocyanins",
            "color_intensity", "hue", "od280_od315", "proline"]
CLASS_NAMES = {1: "class_1", 2: "class_2", 3: "class_3"}
SEED = 42


def sigmoid(z):
    return np.where(z >= 0, 1 / (1 + np.exp(-z)), np.exp(z) / (1 + np.exp(z)))


class NumpyOVRLogisticRegression:
    """Full-batch gradient-descent binary logistic models, one per class."""
    def __init__(self, learning_rate=0.10, iterations=5000, l2=0.01):
        self.learning_rate, self.iterations, self.l2 = learning_rate, iterations, l2

    def _objective_and_gradient(self, xb, y, w):
        p = np.clip(sigmoid(xb @ w), 1e-15, 1 - 1e-15)
        # Mean negative log likelihood + L2 penalty; intercept w[0] is excluded.
        nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        penalty = self.l2 / (2 * len(y)) * np.sum(w[1:] ** 2)
        grad = xb.T @ (p - y) / len(y)
        grad[1:] += self.l2 * w[1:] / len(y)
        return nll + penalty, grad

    def fit(self, x, y):
        self.classes_ = np.unique(y)
        xb = np.c_[np.ones(len(x)), x]
        self.weights_ = []
        histories = []
        for c in self.classes_:
            target = (y == c).astype(float)
            w = np.zeros(xb.shape[1])
            history = []
            for _ in range(self.iterations):
                loss, gradient = self._objective_and_gradient(xb, target, w)
                history.append(loss)
                w -= self.learning_rate * gradient
            self.weights_.append(w)
            histories.append(history)
        self.weights_ = np.vstack(self.weights_)
        self.loss_history_ = np.mean(histories, axis=0)
        return self

    def predict_proba(self, x):
        xb = np.c_[np.ones(len(x)), x]
        scores = sigmoid(xb @ self.weights_.T)
        # OvR scores are independent; normalize only to form a valid distribution for log loss.
        return scores / scores.sum(axis=1, keepdims=True)

    def predict(self, x):
        return self.classes_[np.argmax(self.predict_proba(x), axis=1)]

    def mean_ovr_loss(self, x, y):
        xb = np.c_[np.ones(len(x)), x]
        losses = []
        for c, w in zip(self.classes_, self.weights_):
            losses.append(self._objective_and_gradient(xb, (y == c).astype(float), w)[0])
        return float(np.mean(losses))


def threshold_metrics(y_true, positive_probability, threshold, fn_cost=5, fp_cost=1):
    y_binary = (y_true == 1).astype(int)
    pred = (positive_probability >= threshold).astype(int)
    tn, fp, fn, tp = binary_cm(y_binary, pred)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    return {"threshold": threshold, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0, "cost": int(fn_cost * fn + fp_cost * fp),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def binary_cm(y, p):
    return (int(np.sum((y == 0) & (p == 0))), int(np.sum((y == 0) & (p == 1))),
            int(np.sum((y == 1) & (p == 0))), int(np.sum((y == 1) & (p == 1))))


def accuracy(y, p): return float(np.mean(y == p))
def macro_f1(y, p):
    vals = []
    for c in (1, 2, 3):
        _, fp, fn, tp = binary_cm((y == c).astype(int), (p == c).astype(int))
        q, r = (tp/(tp+fp) if tp+fp else 0), (tp/(tp+fn) if tp+fn else 0)
        vals.append(2*q*r/(q+r) if q+r else 0)
    return float(np.mean(vals))
def multiclass_logloss(y, prob): return float(-np.mean(np.log(np.clip(prob[np.arange(len(y)), y-1], 1e-15, 1))))
def write_csv(path, rows, fields=None):
    rows = list(rows); fields = fields or list(rows[0])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


class NumpyMultinomialLogisticRegression:
    def __init__(self, learning_rate=.10, iterations=5000, l2=.01): self.learning_rate, self.iterations, self.l2 = learning_rate, iterations, l2
    def fit(self, x, y):
        xb = np.c_[np.ones(len(x)), x]; self.weights_ = np.zeros((xb.shape[1], 3)); target = np.eye(3)[y-1]
        for _ in range(self.iterations):
            z = xb @ self.weights_; z -= z.max(axis=1, keepdims=True); p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
            g = xb.T @ (p-target)/len(y); g[1:] += self.l2*self.weights_[1:]/len(y); self.weights_ -= self.learning_rate*g
        return self
    def predict_proba(self, x):
        z = np.c_[np.ones(len(x)), x] @ self.weights_; z -= z.max(axis=1, keepdims=True); p=np.exp(z); return p/p.sum(axis=1, keepdims=True)
    def predict(self, x): return self.predict_proba(x).argmax(axis=1)+1


def main():
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    raw = np.loadtxt(RAW, delimiter=",")
    if raw.shape != (178, 14) or not np.isfinite(raw).all():
        raise ValueError("Unexpected Wine dataset: expected 178 complete rows and 14 columns.")
    with open(ROOT / "data/processed/wine_clean.csv", "w", newline="") as f:
        w=csv.writer(f); w.writerow(["class"]+FEATURES); w.writerows(raw)
    x, y = raw[:, 1:], raw[:, 0].astype(int)
    write_csv(OUT / "tables/data_profile.csv", [{"feature": n, "mean": x[:,i].mean(), "std": x[:,i].std(ddof=1), "min": x[:,i].min(), "max": x[:,i].max(), "missing": 0} for i,n in enumerate(FEATURES)])
    write_csv(OUT / "tables/class_distribution.csv", [{"class": c, "count": int((y==c).sum())} for c in (1,2,3)])
    # Deterministic, stratified 60/20/20 allocation; rows retain original order within each class.
    tr, va, te = [], [], []
    for c in (1,2,3):
        idx=np.where(y==c)[0]; a=round(.6*len(idx)); b=round(.2*len(idx)); tr.extend(idx[:a]); va.extend(idx[a:a+b]); te.extend(idx[a+b:])
    x_train, y_train, x_val, y_val, x_test, y_test = x[tr],y[tr],x[va],y[va],x[te],y[te]
    mu, sd = x_train.mean(axis=0), x_train.std(axis=0); sd[sd==0]=1
    xtr, xva, xte = (x_train-mu)/sd, (x_val-mu)/sd, (x_test-mu)/sd
    write_csv(OUT / "tables/split_summary.csv", [{"split":"train","rows":len(y_train)}, {"split":"validation","rows":len(y_val)}, {"split":"test","rows":len(y_test)}])

    custom = NumpyOVRLogisticRegression().fit(xtr, y_train)
    initial_loss = float(np.log(2))  # each binary model starts at p=0.5, zero penalty
    final_train_loss = float(custom.loss_history_[-1])
    val_loss = custom.mean_ovr_loss(xva, y_val)
    write_csv(OUT / "tables/numpy_loss_summary.csv", [{"measure":"initial train objective","loss":initial_loss},{"measure":"final train objective","loss":final_train_loss},{"measure":"validation objective","loss":val_loss}])
    # SVG is a portable loss plot and avoids a graphics-backend dependency.
    hist=np.array(custom.loss_history_); xx=np.linspace(55,755,len(hist)); yy=365-(hist-hist.min())/(hist.max()-hist.min()+1e-12)*300
    pts=" ".join(f"{a:.1f},{b:.1f}" for a,b in zip(xx,yy))
    (OUT / "figures/numpy_training_loss.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="820" height="430"><rect width="100%" height="100%" fill="white"/><text x="250" y="25">NumPy OvR training objective</text><line x1="55" y1="365" x2="755" y2="365" stroke="black"/><line x1="55" y1="65" x2="55" y2="365" stroke="black"/><polyline points="{pts}" fill="none" stroke="#1f77b4"/><text x="300" y="415">Gradient-descent iteration</text><text x="4" y="55">loss</text></svg>', encoding="utf-8")

    # Fair comparison: same fixed split, same scaler, C=1, lbfgs, and max_iter.
    if SKLEARN_AVAILABLE:
        base = LogisticRegression(C=1.0, solver="lbfgs", max_iter=5000, random_state=SEED); ovr = OneVsRestClassifier(base).fit(xtr, y_train)
        multi = LogisticRegression(C=1.0, solver="lbfgs", max_iter=5000, random_state=SEED).fit(xtr, y_train); engine="scikit-learn"
    else:
        ovr = NumpyOVRLogisticRegression().fit(xtr,y_train); multi = NumpyMultinomialLogisticRegression().fit(xtr,y_train); engine="NumPy fallback (policy blocked scikit-learn DLLs)"
    comparison = []
    for name, model in [("OvR logistic regression", ovr), ("Multinomial logistic regression", multi)]:
        proba, pred = model.predict_proba(xva), model.predict(xva)
        comparison.append({"model": name, "accuracy": accuracy(y_val, pred),
                           "macro_f1": macro_f1(y_val, pred), "log_loss": multiclass_logloss(y_val, proba)})
    write_csv(OUT / "tables/model_comparison_validation.csv", comparison)
    i = 0
    example=[]
    for n,m in [("OvR",ovr),("Multinomial",multi)]:
        p=m.predict_proba(xva[[i]])[0]; example.append({"model":n,"true_class":y_val[i],"predicted_class":m.predict(xva[[i]])[0],"P(class_1)":p[0],"P(class_2)":p[1],"P(class_3)":p[2]})
    write_csv(OUT / "tables/probability_example.csv", example)

    # Positive class is cultivar 1. Cost is 5 per missed class-1 wine and 1 per false alert.
    thresholds = np.arange(0.10, 0.91, 0.10)
    threshold_rows = [threshold_metrics(y_val, multi.predict_proba(xva)[:, 0], t) for t in thresholds]; write_csv(OUT / "tables/threshold_validation.csv", threshold_rows)
    # Minimize cost; if tied, retain the higher threshold (fewer false-positive alerts).
    selected = sorted(threshold_rows, key=lambda r:(r["cost"],-r["threshold"]))[0]; threshold = float(selected["threshold"])
    test_binary = threshold_metrics(y_test, multi.predict_proba(xte)[:, 0], threshold)
    test_binary["accuracy"] = accuracy((y_test == 1).astype(int), (multi.predict_proba(xte)[:, 0] >= threshold).astype(int)); write_csv(OUT / "tables/final_binary_test.csv", [test_binary])
    test_pred = multi.predict(xte)
    cm=[{"actual":c,"pred_1":int(np.sum((y_test==c)&(test_pred==1))),"pred_2":int(np.sum((y_test==c)&(test_pred==2))),"pred_3":int(np.sum((y_test==c)&(test_pred==3)))} for c in (1,2,3)]; write_csv(OUT / "tables/final_multiclass_confusion_matrix.csv", cm)
    write_csv(OUT / "tables/final_multiclass_test.csv", [{"accuracy":accuracy(y_test,test_pred),"macro_f1":macro_f1(y_test,test_pred)}])
    majority = 0; write_csv(OUT / "tables/majority_baseline.csv", [{"training_majority_binary_label":majority,"test_accuracy":accuracy((y_test==1).astype(int),np.full(len(y_test),majority))}])

    metadata = {"dataset": "UCI Wine", "source": "https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data",
                "split": "60% train / 20% validation / 20% test; deterministic stratified allocation",
                "scaler": "StandardScaler fit on train only", "numpy_optimizer": "full-batch GD, lr=0.10, iterations=5000, L2=0.01",
                "threshold_positive_class": 1, "cost": "FN=5, FP=1", "selected_threshold": threshold,
                "comparison_engine": engine, "versions": {"numpy": np.__version__, "scikit_learn": sklearn.__version__ if SKLEARN_AVAILABLE else "unavailable"}}
    (OUT / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"numpy_losses": [initial_loss, final_train_loss, val_loss], "selected_threshold": threshold,
                      "validation_models": comparison, "final_binary": test_binary}, indent=2))


if __name__ == "__main__": main()
