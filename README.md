# Credit Card Fraud Detection

Fraud classification on the
[ULB credit card fraud dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud)
(284,807 transactions, 492 frauds, 0.17%), evaluated on test data that keeps the
real fraud rate.

## Results

Mean of 5 seeds on a 56,962-transaction test set with 98 frauds.

| Model                      | ROC-AUC | PR-AUC | Precision | Recall | False positives |
|----------------------------|--------:|-------:|----------:|-------:|----------------:|
| XGBoost, full data         |   0.987 |  0.862 |     0.918 |  0.812 |             7.2 |
| XGBoost, 5:1 undersampling |   0.981 |  0.754 |     0.841 |  0.778 |            14.4 |
| XGBoost, scale_pos_weight  |   0.981 |  0.743 |     0.839 |  0.796 |            15.0 |
| Isolation Forest           |   0.955 |  0.185 |     0.349 |  0.208 |            37.8 |

- Training on the full data performs best. Undersampling and class weighting
  roughly double the false positives.
- Isolation Forest has a high ROC-AUC but low recall, so models are compared by
  PR-AUC.

## Method

- Stratified 60/20/20 train, validation and test split of the full data.
- Each strategy changes only the training portion.
- The decision threshold maximizes F1 on validation and is applied unchanged to
  test.

## Files

- `credit-card-fraud-detection-predictive-models.ipynb`: data exploration,
  baseline models and the re-evaluation (last section).
- `fraud_eval.py`: the re-evaluation as a script, also printing every individual
  run.

## Run

Download `creditcard.csv` from the dataset page into this folder, then:

```powershell
py -3.12 -m pip install pandas scikit-learn xgboost
```

```powershell
py -3.12 fraud_eval.py creditcard.csv
```

The re-evaluation section of the notebook runs on its own. The earlier cells were
written for Kaggle's environment and also need the plotting libraries, CatBoost
and LightGBM.

## Credits

The notebook builds on Gabriel Preda's Kaggle notebook
[Credit Card Fraud Detection Predictive Models](https://www.kaggle.com/code/gpreda/credit-card-fraud-detection-predictive-models),
licensed under [Apache 2.0](LICENSE). The re-evaluation section, its summary
note and `fraud_eval.py` are additions.
