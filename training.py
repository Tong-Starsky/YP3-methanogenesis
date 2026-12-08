from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def profile_classifier(name, seed, checkpoint=None):
    if name == "TabPFN":
        import torch
        from tabpfn import TabPFNClassifier

        if checkpoint is None or not Path(checkpoint).is_file():
            raise ValueError("Supply the archived v3 classifier checkpoint.")
        torch.set_num_threads(4)
        estimator = TabPFNClassifier(
            model_path=str(checkpoint),
            n_estimators=4,
            device="cpu",
            random_state=seed,
            n_preprocessing_jobs=1,
            ignore_pretraining_limits=True,
            show_progress_bar=False,
        )
    elif name == "HGB":
        estimator = HistGradientBoostingClassifier(
            max_iter=180,
            max_leaf_nodes=8,
            learning_rate=0.05,
            l2_regularization=2,
            random_state=seed,
        )
    elif name == "ExtraTrees":
        estimator = ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            max_features=0.85,
            n_jobs=4,
            random_state=seed,
        )
    elif name == "Logistic":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.5, max_iter=3000, random_state=seed),
        )
    else:
        raise ValueError(name)
    return make_pipeline(SimpleImputer(strategy="median"), estimator)


def profile_scores(x, y, study, profiles, name="TabPFN", checkpoint=None):
    if not x.columns.equals(profiles.columns):
        raise ValueError("Training and reference feature columns must match in order.")
    y = np.asarray(y)
    if not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected both binary labels, 0 and 1.")
    y = y.astype(int)
    splitter = GroupShuffleSplit(n_splits=500, test_size=0.25, random_state=20260805)
    scores = []
    for train, test in splitter.split(x, y, study):
        if min(np.unique(y[train]).size, np.unique(y[test]).size) < 2:
            continue
        repeat = len(scores)
        model = profile_classifier(name, 20260805 + repeat, checkpoint)
        model.fit(x.iloc[train], y[train])
        batch = pd.concat([profiles, x.iloc[test]], ignore_index=True)
        p = model.predict_proba(batch)[: len(profiles), 1]
        first_rank = rankdata(-p, method="min")
        last_rank = rankdata(-p, method="max")
        # A tied group shares the remaining positions in the top 15.
        top15_fraction = np.clip((16 - first_rank) / (last_rank - first_rank + 1), 0, 1)
        scores.append(
            pd.DataFrame(
                {
                    "repeat": repeat,
                    "profile_id": profiles.index,
                    "support": p,
                    "rank": rankdata(-p),
                    "top15_fraction": top15_fraction,
                }
            )
        )
        if len(scores) == 30:
            return pd.concat(scores, ignore_index=True)
    raise ValueError("Fewer than 30 valid study splits.")


def rate_predictions(x, rate, fold_preprocessor, tabpfn=True):
    from sklearn.ensemble import HistGradientBoostingRegressor

    y = np.log10(np.maximum(np.asarray(rate, dtype=float), 1e-9))
    repeats, offset = (10, 900) if tabpfn else (30, 0)
    splits = ShuffleSplit(
        n_splits=repeats, test_size=0.25, random_state=20260902 + offset
    )
    predictions = []
    for rep, (train, test) in enumerate(splits.split(x), 1):
        seed = 20260902 + rep
        if tabpfn:
            from tabpfn import TabPFNRegressor

            reg = TabPFNRegressor(
                n_estimators=4,
                device="cpu",
                random_state=seed,
                n_preprocessing_jobs=1,
                ignore_pretraining_limits=True,
                show_progress_bar=False,
            )
        else:
            reg = HistGradientBoostingRegressor(
                max_iter=220,
                max_leaf_nodes=10,
                learning_rate=0.05,
                l2_regularization=2,
                random_state=seed,
            )
        model = make_pipeline(clone(fold_preprocessor), reg)
        model.fit(x.iloc[train], y[train])
        predictions.append(
            pd.DataFrame(
                {
                    "repeat": rep,
                    "row_index": test,
                    "observed_log10_rate": y[test],
                    "predicted_log10_rate": model.predict(x.iloc[test]),
                }
            )
        )
    return pd.concat(predictions, ignore_index=True)
