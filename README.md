# Predicting league rank in Top Eleven

My solution to the Nordeus data science challenge: given what is known about a football
club before the season starts, predict where it finishes in its league (1 = champion,
14 = last). The metric is mean absolute error (MAE). What helps most is comparing each club with its 13 rivals
in the same league, not only looking at its own numbers.

Read the full story in the blog post
[Feature engineering for beginners: the Nordeus challenge](https://jovanailin.github.io/posts/learn/01-league-rank/).
For a step-by-step run with outputs, open [notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb).

## Results

5-fold cross-validation on the training season. Whole leagues are held out together.

| Approach | Features | MAE, rounded | MAE, each rank once per league |
|---|---|---|---|
| Always predict the middle (7.5) | none | 3.500 | n/a |
| Sort the league by squad stars | 1 column | n/a | 2.347 |
| Gradient boosting | raw | 2.343 | 2.323 |
| Ridge regression | raw + league-relative | 1.936 | 2.006 |
| **Gradient boosting** | **raw + league-relative** | **1.839** | 1.906 |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                          # 7 tests, about 2 seconds
python -m league_rank.evaluate  # cross-validated comparison -> reports/results.md
python -m league_rank.predict   # trains on season 173 -> predictions.csv
```

## Layout

```
data/               jobfair_train.csv (season 173), jobfair_test.csv (season 174)
src/league_rank/    loading, features, models, evaluation, final predictions
tests/              checks for leakage and feature correctness
reports/            results table
notebooks/          walkthrough.ipynb: the package run step by step, with outputs
predictions.csv     predicted ranks for season 174
pyproject.toml
```
