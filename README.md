# Sales Prediction using Python

A machine learning project that predicts sales from TV, radio, and newspaper advertising spend.

## Dataset

The dataset contains 200 records. The three input features are `TV`, `Radio`, and `Newspaper`. The target variable is `Sales`.

## Models and results

Both models were evaluated on the same 40-record test set.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 1.461 | 1.782 | 0.8994 |
| Random Forest | 0.620 | 0.769 | 0.9813 |

Random Forest performed better on this test set. Its mean R² across five cross-validation folds was 0.9755, with a standard deviation of 0.0095.

## Run locally

Install the dependencies:

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

Train and save the models:

```bash
python sales_prediction.py
```

Close each plot window to let the script continue.

Load the saved Random Forest model and enter advertising spend:

```bash
python predict.py
```

## Example

For TV = 200, Radio = 30, and Newspaper = 40, the saved Random Forest model predicted sales of **18.31**.

## Key finding

TV had the highest feature importance in the Random Forest model, followed by radio and newspaper. Feature importance describes the model's predictions; it does not establish advertising profitability or causation.