
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.calibration import calibration_curve

DATA_PATH = Path("data/ipl/training_states.csv")
MODEL_PATH = Path("models/win_probability_model.joblib")
REPORT_PATH = Path("models/reliability_report.txt")

FEATURES = [
    "score",
    "wickets",
    "balls_remaining",
    "runs_required",
    "target",
    "current_run_rate",
    "required_run_rate",
]


def split_by_match(X, y, groups, test_size, seed):
    """Split whole matches, never individual deliveries."""
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=seed,
    )
    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    assert set(groups.iloc[train_idx]).isdisjoint(
        set(groups.iloc[test_idx])
    )

    return train_idx, test_idx


def predict_win_probability(model, calibrator, X):
    raw = model.predict_proba(X)
    win_column = list(model.classes_).index(1)
    raw_win = raw[:, win_column]

    return calibrator.predict_proba(
        raw_win.reshape(-1, 1)
    )[:, list(calibrator.classes_).index(1)]


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Training data not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    required = set(FEATURES + ["match_id", "batting_won"])
    missing = required - set(data.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    data = data.dropna(subset=list(required)).copy()
    data["match_id"] = data["match_id"].astype(str)

    X = data[FEATURES].astype(float)
    y = data["batting_won"].astype(int)
    groups = data["match_id"]

    if y.nunique() != 2:
        raise ValueError("Dataset must contain wins and losses.")

    # Try deterministic splits until each subset has both outcomes.
    selected = None

    for seed in range(100):
        trainval_idx, test_idx = split_by_match(
            X, y, groups, test_size=0.20, seed=seed
        )

        X_trainval = X.iloc[trainval_idx]
        y_trainval = y.iloc[trainval_idx]
        groups_trainval = groups.iloc[trainval_idx]

        for inner_seed in range(100):
            train_rel, calib_rel = split_by_match(
                X_trainval,
                y_trainval,
                groups_trainval,
                test_size=0.25,
                seed=inner_seed,
            )

            if (
                y_trainval.iloc[train_rel].nunique() == 2
                and y_trainval.iloc[calib_rel].nunique() == 2
                and y.iloc[test_idx].nunique() == 2
            ):
                selected = (
                    trainval_idx[train_rel],
                    trainval_idx[calib_rel],
                    test_idx,
                )
                break

        if selected is not None:
            break

    if selected is None:
        raise RuntimeError(
            "Could not create train/calibration/test splits "
            "with both outcomes. Check the labels and matches."
        )

    train_idx, calib_idx, test_idx = selected

    # Confirm all three groups of matches are disjoint.
    train_matches = set(groups.iloc[train_idx])
    calib_matches = set(groups.iloc[calib_idx])
    test_matches = set(groups.iloc[test_idx])

    assert train_matches.isdisjoint(calib_matches)
    assert train_matches.isdisjoint(test_matches)
    assert calib_matches.isdisjoint(test_matches)

    print("Training matches:", len(train_matches))
    print("Calibration matches:", len(calib_matches))
    print("Test matches:", len(test_matches))

    model = RandomForestClassifier(
        n_estimators=250,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    print("\nTraining Random Forest...")
    model.fit(X.iloc[train_idx], y.iloc[train_idx])

    # Fit a sigmoid calibration mapping using separate matches.
    raw_calib = model.predict_proba(X.iloc[calib_idx])
    win_col = list(model.classes_).index(1)
    raw_calib_win = raw_calib[:, win_col]

    calibrator = LogisticRegression()
    calibrator.fit(
        raw_calib_win.reshape(-1, 1),
        y.iloc[calib_idx],
    )

    # Evaluate once on matches never used for fitting or calibration.
    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]

    raw_test = model.predict_proba(X_test)[:, win_col]
    calibrated_test = predict_win_probability(
        model, calibrator, X_test
    )

    def metrics(name, probabilities):
        predictions = (probabilities >= 0.5).astype(int)

        return {
            "name": name,
            "accuracy": accuracy_score(y_test, predictions),
            "brier": brier_score_loss(y_test, probabilities),
            "log_loss": log_loss(
                y_test, probabilities, labels=[0, 1]
            ),
        }

    results = [
        metrics("Raw Random Forest", raw_test),
        metrics("Calibrated model", calibrated_test),
    ]

    report = []
    report.append("HELD-OUT MATCH RELIABILITY REPORT")
    report.append("=" * 40)
    report.append(
        f"Training matches: {len(train_matches)}"
    )
    report.append(
        f"Calibration matches: {len(calib_matches)}"
    )
    report.append(f"Test matches: {len(test_matches)}")
    report.append(
        f"Test states: {len(test_idx)}"
    )
    report.append(
        f"Test outcome counts: {y_test.value_counts().to_dict()}"
    )

    for result in results:
        line = (
            f"{result['name']}: "
            f"accuracy={result['accuracy']:.4f}, "
            f"Brier={result['brier']:.4f}, "
            f"log_loss={result['log_loss']:.4f}"
        )
        report.append(line)

    # Calibration curve: observed win rate by probability bin.
    observed, predicted = calibration_curve(
        y_test,
        calibrated_test,
        n_bins=10,
        strategy="quantile",
    )

    report.append("\nCALIBRATION BINS")
    report.append("Mean predicted probability | Observed win rate")

    # Quantile bin edges make this report easy to inspect.
    bins = pd.qcut(
        pd.Series(calibrated_test),
        q=10,
        duplicates="drop",
    )

    calibration_df = pd.DataFrame({
        "bin": bins.astype(str).to_numpy(),
        "predicted": calibrated_test,
        "actual": y_test.to_numpy(),
    })

    for _, group in calibration_df.groupby("bin", sort=False):
        report.append(
            f"{group['predicted'].mean():.3f} | "
            f"{group['actual'].mean():.3f} "
            f"(n={len(group)})"
        )

    text = "\n".join(report)
    print("\n" + text)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Keep the same path that app.py already loads.
    joblib.dump({
        "model": model,
        "calibrator": calibrator,
        "features": FEATURES,
        "target_definition": (
            "Probability that the second-innings batting team wins"
        ),
        "training_note": (
            "Match-grouped train/calibration/test split. "
            "Sigmoid calibration fitted on separate matches."
        ),
    }, MODEL_PATH)

    REPORT_PATH.write_text(text, encoding="utf-8")

    print("\nUpdated model:", MODEL_PATH.resolve())
    print("Report saved:", REPORT_PATH.resolve())


if __name__ == "__main__":
    main()
