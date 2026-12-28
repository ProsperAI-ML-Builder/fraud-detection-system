# Credit Card Fraud Detection

A machine learning system that scores card transactions for fraud, built with XGBoost and explained with SHAP. A FastAPI service wraps the trained model so any application can send a transaction and get a fraud probability back.

Portfolio: https://prosperai-ml-builder.github.io/

## Live demo

Coming soon. The API is currently tested locally, and deployment is the next step.

## The problem

Fraud is rare but costly. A model that always says "not fraud" would still look 99.8% accurate on this data, so the goal here is to catch as many real frauds as possible without flagging too many legitimate customers.

## Dataset

- Source: the [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from the Machine Learning Group at ULB, on Kaggle
- 284,807 transactions made by European cardholders in September 2013
- Only 492 are fraud (0.172%), so the data is heavily imbalanced
- 30 input features: `Time`, `Amount`, and `V1` to `V28`, which are anonymised features produced by PCA. Their real meaning is not public.

The dataset is not included in this repo. See "Run the project" below.

## Approach

1. Explored the data: no missing values, extreme class imbalance, skewed transaction amounts
2. Split into 80% training and 20% test data, stratified so both keep the same fraud share
3. Trained an XGBoost classifier (200 trees, max depth 4, learning rate 0.1), with `scale_pos_weight` set to about 577 to account for the imbalance
4. Evaluated on the hidden test set using precision, recall, ROC-AUC and PR-AUC instead of accuracy
5. Explained the model's decisions with SHAP
6. Saved the model and served it through a FastAPI app

## Results (test set: 56,962 transactions, 98 frauds)

| Metric | Value |
|---|---|
| Frauds caught (recall) | 82 of 98 (83.7%) |
| Precision on fraud | 62.6% |
| False alarms | 49 of 56,864 normal transactions |
| ROC-AUC | 0.986 |
| PR-AUC | 0.853 |

With only 98 frauds in the test set, each case moves these numbers noticeably, so treat them as approximate.

## Explainability

SHAP shows which features push a transaction toward fraud. `V14`, `V4`, `V10` and `V12` have the strongest influence. A low `V14` is the clearest sign of fraud. Because the `V` features are anonymised, the model's reasoning can be ranked but not translated into real-world terms.

## API

| Endpoint | What it does |
|---|---|
| `GET /health` | Checks that the service is running |
| `GET /samples` | Returns example transactions (real test-set rows) |
| `POST /predict` | Takes the 30 features and returns the fraud probability and a decision |

Example response:

```json
{
  "fraud_probability": 0.9999,
  "is_fraud": true,
  "threshold": 0.5
}
```

## Project structure

```
app/            FastAPI service and sample transactions
data/           dataset (not tracked by Git)
models/         trained model and feature order
notebooks/      exploration, training, evaluation and SHAP
requirements.txt
```

## Run the project

1. Clone the repo and create a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate
   python -m pip install -r requirements.txt
   ```
   (On Mac or Linux, activate with `source venv/bin/activate`.)
2. Start the API:
   ```
   python -m uvicorn app.main:app --reload
   ```
3. Open `http://127.0.0.1:8000/docs` to try it.

To re-run the notebook, download `creditcard.csv` from Kaggle and place it in the `data/` folder.

## Limitations

- The model is trained on a 2013 dataset of European card transactions. A real company would train on its own current data.
- The anonymised features mean this exact model cannot score real-world payments.
- Fraud patterns change over time, so a production model needs regular retraining and monitoring.

## Tools

Python, pandas, scikit-learn, XGBoost, SHAP, FastAPI, Uvicorn, Git and GitHub

Built by Prosper ([ProsperAI-ML-Builder](https://github.com/ProsperAI-ML-Builder)).