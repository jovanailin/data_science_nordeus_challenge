"""Models and the three ways of turning a model score into a league rank."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import LEAGUE_SIZE

SEED = 42


def ridge():
    # The scaler lives inside the pipeline, so it is fitted on training folds only.
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def random_forest():
    return RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=SEED)


def gradient_boosting():
    return lgb.LGBMRegressor(
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=31,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=SEED,
        verbose=-1,
    )


def as_score(pred: pd.Series) -> pd.Series:
    """Keep the model output as it is (a decimal number such as 6.4)."""
    return pred.clip(1, LEAGUE_SIZE)


def as_rounded(pred: pd.Series) -> pd.Series:
    """Round to the nearest whole rank. Two clubs in a league may share a rank."""
    return np.rint(pred).clip(1, LEAGUE_SIZE).astype(int)


def as_league_order(pred: pd.Series, league: pd.Series) -> pd.Series:
    """Sort the clubs of each league by score and hand out ranks 1..14, each once."""
    return pred.groupby(league).rank(method="first").astype(int)
