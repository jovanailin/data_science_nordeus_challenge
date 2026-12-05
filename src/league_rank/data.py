"""Loading the challenge data."""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

TARGET = "league_rank"
GROUP = "league_id"
LEAGUE_SIZE = 14

PAYMENT_SEGMENTS = {
    "0) NonPayer": 0,
    "1) ExPayer": 1,
    "2) Minnow": 2,
    "3) Dolphin": 3,
    "4) Whale": 4,
}


def load_train(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Season 173: one row per club, with the final ``league_rank`` (1 = champion)."""
    return pd.read_csv(Path(data_dir) / "jobfair_train.csv")


def load_test(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Season 174: same columns as train, without ``league_rank``."""
    return pd.read_csv(Path(data_dir) / "jobfair_test.csv")
