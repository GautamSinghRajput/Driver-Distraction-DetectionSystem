"""
Classical machine-learning baseline: HOG + colour histogram + edge features -> SVM.
SVM = Support Vector Machine. Use it to compare against the deep model in your report.

    python -m src.classical_baseline
    python -m src.classical_baseline --max-per-class 300   # faster
Uses the same split file as the deep model (outputs/splits.json) when it exists.
"""
import argparse
import json

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm

from . import config
from .dataset import load_samples, split_samples, save_splits, load_splits
from .plots import plot_confusion
from .features import extract_features
from .preprocessing import load_image
from sklearn.metrics import confusion_matrix


def featurize(samples, desc):
    X = np.stack([extract_features(load_image(s["path"])) for s in tqdm(samples, desc=desc)])
    y = np.array([s["label"] for s in samples])
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(config.DATA_DIR))
    ap.add_argument("--max-per-class", type=int, default=0)
    args = ap.parse_args()

    split_path = config.OUTPUT_DIR / "splits.json"
    if split_path.exists():
        splits = load_splits(split_path)
        print("Using existing splits.json")
    else:
        splits = split_samples(load_samples(args.data_dir))
        save_splits(splits, split_path)

    def limit(lst):
        if not args.max_per_class:
            return lst
        out, c = [], {}
        for s in lst:
            c[s["label"]] = c.get(s["label"], 0) + 1
            if c[s["label"]] <= args.max_per_class:
                out.append(s)
        return out

    Xtr, ytr = featurize(limit(splits["train"]), "features (train)")
    Xte, yte = featurize(limit(splits["test"]), "features (test)")
    print(f"Feature vector length: {Xtr.shape[1]}")

    n_comp = int(min(200, Xtr.shape[0] - 1, Xtr.shape[1]))
    clf = make_pipeline(StandardScaler(), PCA(n_components=n_comp, random_state=config.SEED),
                        SVC(kernel="rbf", C=10, gamma="scale"))
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)

    labels = list(range(config.NUM_CLASSES))
    names = [f"{c} {config.CLASS_NAMES[c]}" for c in config.CLASS_CODES]
    report = classification_report(yte, pred, labels=labels, target_names=names, zero_division=0)
    metrics = {"accuracy": accuracy_score(yte, pred),
               "macro_f1": f1_score(yte, pred, average="macro", zero_division=0)}
    print(report); print(metrics)

    config.OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    joblib.dump(clf, config.OUTPUT_DIR / "svm_baseline.joblib")
    json.dump(metrics, open(config.OUTPUT_DIR / "baseline_metrics.json", "w"), indent=2)
    open(config.OUTPUT_DIR / "baseline_report.txt", "w").write(report)
    plot_confusion(confusion_matrix(yte, pred, labels=labels), config.CLASS_CODES,
                   config.OUTPUT_DIR / "baseline_confusion_matrix.png",
                   title="SVM baseline - confusion matrix")


if __name__ == "__main__":
    main()
