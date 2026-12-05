| Approach | Features | MAE, decimal score | MAE, rounded | MAE, each rank once per league |
|---|---|---|---|---|
| Always predict the middle (7.5) | none | 3.500 | 3.500 | n/a |
| Sort the league by squad stars | 1 column | n/a | n/a | 2.347 |
| Ridge regression | raw | 2.610 | 2.603 | 2.693 |
| Random forest (original notebook's model) | raw | 2.385 | 2.375 | 2.386 |
| Gradient boosting | raw | 2.354 | 2.343 | 2.323 |
| Ridge regression | raw + league-relative | 1.948 | 1.936 | 2.006 |
| Gradient boosting | raw + league-relative | 1.852 | 1.839 | 1.906 |
