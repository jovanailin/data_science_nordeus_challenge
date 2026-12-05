"""Train on season 173 and write predictions for season 174.

Run with:  python -m league_rank.predict
"""
from pathlib import Path

import pandas as pd

from . import models
from .data import TARGET, load_test, load_train
from .features import relative_features

OUTPUT = Path(__file__).resolve().parents[2] / "predictions.csv"


def main(output: Path = OUTPUT) -> pd.DataFrame:
    train, test = load_train(), load_test()
    model = models.gradient_boosting().fit(relative_features(train), train[TARGET])
    pred = pd.Series(model.predict(relative_features(test)), index=test.index)
    # The challenge asks for whole ranks; rounding scored best in cross-validation.
    out = pd.DataFrame({"club_id": test["club_id"], TARGET: models.as_rounded(pred)})
    out.to_csv(output, index=False)
    print(f"wrote {len(out)} predictions to {output}")
    return out


if __name__ == "__main__":
    main()
