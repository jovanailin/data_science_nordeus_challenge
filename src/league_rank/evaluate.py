"""Compare the approaches with cross-validation and write reports/results.md.

Run with:  python -m league_rank.evaluate
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold

from . import models
from .data import GROUP, LEAGUE_SIZE, TARGET, load_train
from .features import raw_features, relative_features

REPORTS = Path(__file__).resolve().parents[2] / "reports"
N_SPLITS = 5


def cross_validate(make_model, X: pd.DataFrame, df: pd.DataFrame) -> dict:
    """Out-of-fold MAE. Whole leagues are held out, never single clubs.

    A random split would put some clubs of a league in training and their rivals
    in validation. Because the ranks in a league always are 1..14, the model could
    then partly work out the answer from the rivals it has already seen.
    """
    y, league = df[TARGET], df[GROUP]
    oof = pd.Series(np.nan, index=df.index)
    for train_idx, val_idx in GroupKFold(N_SPLITS).split(X, y, league):
        model = make_model().fit(X.iloc[train_idx], y.iloc[train_idx])
        oof.iloc[val_idx] = model.predict(X.iloc[val_idx])
    return score_predictions(oof, df)


def score_predictions(pred: pd.Series, df: pd.DataFrame) -> dict:
    y, league = df[TARGET], df[GROUP]
    return {
        "mae_score": mean_absolute_error(y, models.as_score(pred)),
        "mae_rounded": mean_absolute_error(y, models.as_rounded(pred)),
        "mae_league_order": mean_absolute_error(y, models.as_league_order(pred, league)),
    }


def run() -> pd.DataFrame:
    df = load_train()
    X_raw, X_rel = raw_features(df), relative_features(df)

    middle = pd.Series((LEAGUE_SIZE + 1) / 2, index=df.index)
    stars_only = -df["avg_stars_top_11_players"]  # more stars = better (lower) rank

    rows = [
        # No league order here: with 14 identical scores it would be arbitrary.
        {"approach": "Always predict the middle (7.5)", "features": "none",
         **{**score_predictions(middle, df), "mae_league_order": np.nan}},
        {"approach": "Sort the league by squad stars", "features": "1 column",
         "mae_score": np.nan, "mae_rounded": np.nan,
         "mae_league_order": mean_absolute_error(
             df[TARGET], models.as_league_order(stars_only, df[GROUP]))},
    ]
    experiments = [
        ("Ridge regression", "raw", models.ridge, X_raw),
        ("Random forest (original notebook's model)", "raw", models.random_forest, X_raw),
        ("Gradient boosting", "raw", models.gradient_boosting, X_raw),
        ("Ridge regression", "raw + league-relative", models.ridge, X_rel),
        ("Gradient boosting", "raw + league-relative", models.gradient_boosting, X_rel),
    ]
    for name, features, make_model, X in experiments:
        print(f"cross-validating: {name} ({features})", flush=True)
        rows.append({"approach": name, "features": features, **cross_validate(make_model, X, df)})

    results = pd.DataFrame(rows)
    REPORTS.mkdir(exist_ok=True)
    results.to_csv(REPORTS / "results.csv", index=False)
    (REPORTS / "results.md").write_text(to_markdown(results))
    return results


def to_markdown(results: pd.DataFrame) -> str:
    fmt = lambda v: "n/a" if pd.isna(v) else f"{v:.3f}"
    lines = [
        "| Approach | Features | MAE, decimal score | MAE, rounded | MAE, each rank once per league |",
        "|---|---|---|---|---|",
    ]
    for r in results.itertuples():
        lines.append(f"| {r.approach} | {r.features} | {fmt(r.mae_score)} | "
                     f"{fmt(r.mae_rounded)} | {fmt(r.mae_league_order)} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(to_markdown(run()))
