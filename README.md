# Fraud Detection System

A machine learning system that flags potentially fraudulent credit card transactions in real time, built end-to-end — from raw data to a live, testable API.

## The problem

Credit card fraud is rare but expensive. In this dataset, fraud makes up just **0.17% of transactions** — meaning a model that simply guessed "not fraud" every single time would be 99.8% accurate, and completely useless. The real challenge isn't building a model; it's building one that catches fraud without burying a bank's fraud team in false alarms.

This project explores that exact trade-off, the way a real fraud-detection team would have to.

## What I built

- Explored and understood a real, heavily imbalanced dataset (284,807 transactions, only 492 fraudulent)
- Tested four different strategies for handling class imbalance, and compared them honestly rather than picking whichever number looked best in isolation
- Built a clean, reusable training pipeline (not a one-off notebook)
- Deployed the trained model as a live REST API using FastAPI
- Wrote automated tests to verify the API works correctly
- Used Git properly throughout, including version-controlling code while excluding large generated files (the right industry pattern)

## The results

| Approach | Precision (catching fraud correctly) | Recall (% of fraud actually caught) | False alarms | Fraud missed |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.83 | 0.63 | 13 | 36 |
| Logistic Regression (class-balanced) | 0.06 | 0.92 | 1,386 | 8 |
| **XGBoost (weighted) — chosen model** | **0.89** | **0.84** | **10** | **16** |
| XGBoost + SMOTE | 0.72 | 0.86 | 32 | 14 |

**Why XGBoost (weighted) won:** it wasn't the model with the single highest recall — that was the heavily class-balanced logistic regression, which caught almost every fraud case but at the cost of 1,386 false alarms. In a real bank, that volume of false alerts would overwhelm a fraud team and erode customer trust ("alert fatigue" is a well-documented operational problem). XGBoost with weighted classes caught 84% of fraud while keeping false alarms nearly as low as the most conservative model. It's the most *operationally realistic* choice, not just the mathematically "best" one on a single metric — and that distinction is the actual point of this project.

## How it's built

fraud_detection_ml/

├── data/              # dataset (not tracked in git — see setup below)

├── notebooks/         # exploratory analysis

├── src/

│   ├── train.py       # end-to-end training pipeline

│   └── api.py         # FastAPI app serving the trained model

├── tests/

│   └── test_api.py    # automated tests for the API

The notebook is where I explored, questioned, and compared approaches. `train.py` is the cleaned-up, production version of that same logic — reproducible end-to-end with one command. `api.py` takes the trained model and exposes it as something an actual application could call.

## Tech stack

Python · pandas · scikit-learn · XGBoost · imbalanced-learn (SMOTE) · FastAPI · pytest · Git

## Running it yourself

1. Clone this repo and set up a virtual environment:
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
2. Download the dataset from [Kaggle's Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place `creditcard.csv` in the `data/` folder.
3. Train the model:
   cd src
   python train.py
4. Run the API: uvicorn api:app --reload
5. Visit `http://127.0.0.1:8000/docs` to test predictions interactively.
6. Run the tests: pytest tests/

## Why I built this

I wanted a project that reflected what fraud detection actually looks like at a company — not just "train a model and report accuracy," but the harder, more honest work of weighing trade-offs, defending a choice, and shipping something that runs, not just something that scores well in a notebook.

#Author
Rabiya Farheen, M.Sc Data Science, TU Braunschweig, Germany
