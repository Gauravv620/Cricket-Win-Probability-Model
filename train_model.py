
from pathlib import Path
import csv
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss

warnings.filterwarnings("ignore")

DATA_DIR = Path("data/ipl")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

FEATURES = [
    "score",
    "wickets",
    "balls_remaining",
    "runs_required",
    "target",
    "current_run_rate",
    "required_run_rate",
]


def read_info(path):
    """Read Cricsheet's variable-width metadata rows."""
    info = {}

    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if len(row) >= 3 and row[0] == "info":
                key = row[1]
                value = row[2:]

                if key in {"winner", "match_id", "overs"}:
                    info[key] = value[0]

                elif key == "target_runs" and len(value) >= 2:
                    # Example: info,target_runs,2,208
                    info["target_runs"] = value[1]

                elif key == "target_overs" and len(value) >= 2:
                    info["target_overs"] = value[1]

                elif key == "outcome":
                    info["outcome"] = value[0]

    return info


def load_matches():
    matches = []
    skipped = 0

    for path in DATA_DIR.rglob("*.csv"):
        if path.stem.endswith("_info"):
            continue

        try:
            df = pd.read_csv(path, low_memory=False)

            required = {
                "match_id", "innings", "batting_team",
                "runs_off_bat", "extras", "wides", "noballs",
                "player_dismissed",
            }
            if not required.issubset(df.columns):
                continue

            info_path = path.with_name(path.stem + "_info.csv")
            if not info_path.exists():
                skipped += 1
                continue

            info = read_info(info_path)

            # Only use matches with a known official winner.
            winner = info.get("winner")
            if not winner or winner.lower() in {
                "none", "unknown", "no result"
            }:
                skipped += 1
                continue

            df["match_id"] = str(df["match_id"].iloc[0])
            df["innings"] = pd.to_numeric(
                df["innings"], errors="coerce"
            )

            # Use only the first two innings; exclude Super Overs.
            first = df[df["innings"] == 1].copy()
            second = df[df["innings"] == 2].copy()

            if first.empty or second.empty:
                skipped += 1
                continue

            if first["batting_team"].nunique() != 1:
                skipped += 1
                continue
            if second["batting_team"].nunique() != 1:
                skipped += 1
                continue

            first_team = first["batting_team"].iloc[0]
            batting_team = second["batting_team"].iloc[0]

            if first_team == batting_team:
                skipped += 1
                continue

            numeric_cols = [
                "runs_off_bat", "extras", "wides", "noballs"
            ]
            for col in numeric_cols:
                df[col] = pd.to_numeric(
                    df[col], errors="coerce"
                ).fillna(0)

            df["total_runs"] = df["runs_off_bat"] + df["extras"]
            df["legal_ball"] = (
                (df["wides"] == 0) & (df["noballs"] == 0)
            ).astype(int)
            df["is_wicket"] = (
                df["player_dismissed"].notna().astype(int)
            )

            first = df[df["innings"] == 1].copy()
            second = df[df["innings"] == 2].copy()

            first_score = int(first["total_runs"].sum())

            # Cricsheet target_runs is preferable for revised targets.
            if "target_runs" in info:
                target = int(float(info["target_runs"]))
            else:
                target = first_score + 1

            overs = int(float(info.get("overs", 20)))
            if "target_overs" in info:
                try:
                    overs = min(
                        overs, int(float(info["target_overs"]))
                    )
                except ValueError:
                    pass

            max_balls = overs * 6
            if max_balls <= 0:
                skipped += 1
                continue

            batting_won = int(winner == batting_team)

            # Skip tied scores: winner metadata alone is insufficient
            # to model tie-breaks or Super Over outcomes correctly.
            second_score = int(second["total_runs"].sum())
            if second_score == target - 1:
                skipped += 1
                continue

            second = second.sort_values(
                ["ball", "actual_delivery"], kind="stable"
            )

            score = 0
            wickets = 0
            legal_balls = 0

            for row in second.itertuples(index=False):
                score += int(row.total_runs)
                wickets += int(row.is_wicket)
                legal_balls += int(row.legal_ball)

                # Don't create states after the chase has finished.
                if score >= target or wickets >= 10:
                    continue

                if legal_balls > max_balls:
                    continue

                remaining = max_balls - legal_balls
                required = max(0, target - score)
                overs_bowled = legal_balls / 6

                current_rr = (
                    score / overs_bowled
                    if overs_bowled else 0.0
                )
                required_rr = (
                    required / (remaining / 6)
                    if remaining else 0.0
                )

                matches.append({
                    "match_id": str(row.match_id),
                    "score": score,
                    "wickets": min(wickets, 10),
                    "balls_remaining": remaining,
                    "runs_required": required,
                    "target": target,
                    "current_run_rate": current_rr,
                    "required_run_rate": required_rr,
                    "batting_won": batting_won,
                })

        except Exception as exc:
            skipped += 1
            print(f"Skipped {path.name}: {exc}")

    print("Matches/files skipped:", skipped)
    return pd.DataFrame(matches)


def main():
    print("Loading match outcomes and delivery data...")
    rows = load_matches()

    if rows.empty:
        raise RuntimeError(
            "No training states generated. Check metadata and data paths."
        )

    print("Training states:", len(rows))
    print("Matches represented:", rows["match_id"].nunique())
    print("Outcome counts:")
    print(rows.groupby("match_id")["batting_won"].first().value_counts())

    # Keep every delivery from a match in the same split.
    X = rows[FEATURES]
    y = rows["batting_won"]
    groups = rows["match_id"]

    if y.nunique() != 2:
        raise RuntimeError("Need both win and loss outcomes to train.")

    # Try several deterministic group splits to find both classes
    # in both train and test sets.
    selected = None

    for seed in range(100):
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=0.20, random_state=seed
        )
        train_idx, test_idx = next(splitter.split(X, y, groups))

        if (
            y.iloc[train_idx].nunique() == 2
            and y.iloc[test_idx].nunique() == 2
        ):
            selected = train_idx, test_idx
            break

    if selected is None:
        raise RuntimeError(
            "Could not create a group split with both outcomes. "
            "Inspect the available matches and labels."
        )

    train_idx, test_idx = selected

    assert set(groups.iloc[train_idx]).isdisjoint(
        set(groups.iloc[test_idx])
    )

    model = RandomForestClassifier(
        n_estimators=250,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X.iloc[train_idx], y.iloc[train_idx])

    # Locate the probability column for class 1 explicitly.
    win_col = list(model.classes_).index(1)
    probabilities = model.predict_proba(X.iloc[test_idx])[:, win_col]
    predictions = (probabilities >= 0.5).astype(int)
    y_test = y.iloc[test_idx]

    print("\n--- Held-out match evaluation ---")
    print("Training matches:", groups.iloc[train_idx].nunique())
    print("Testing matches:", groups.iloc[test_idx].nunique())
    print("Test class counts:")
    print(y_test.value_counts().to_dict())
    print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
    print("Brier score:", round(
        brier_score_loss(y_test, probabilities), 4
    ))
    print("Log loss:", round(
        log_loss(y_test, probabilities, labels=[0, 1]), 4
    ))

    artifact = {
        "model": model,
        "features": FEATURES,
        "target_definition": (
            "Probability that the second-innings batting team wins"
        ),
        "training_note": (
            "Initial historical IPL chase model; match-grouped test split. "
            "Not probability-calibrated. Some unusual match outcomes "
            "may require additional filtering."
        ),
    }

    output_path = MODEL_DIR / "win_probability_model.joblib"
    joblib.dump(artifact, output_path)
    rows.to_csv(DATA_DIR / "training_states.csv", index=False)

    print("\nModel saved:", output_path.resolve())
    print("Training data saved:",
          (DATA_DIR / "training_states.csv").resolve())


if __name__ == "__main__":
    main()
