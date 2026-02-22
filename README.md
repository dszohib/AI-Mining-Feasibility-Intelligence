# AI Mining Feasibility & Risk Intelligence System

Machine Learning system to evaluate mining project feasibility by:

- Predicting Net Present Value (Regression)
- Classifying Financial Feasibility (Binary Classification)

## Python Version
Compatible with Python 3.14.1

## Installation

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

## Run Steps

1. Generate Dataset
python generate_dataset.py

2. Train Models
python train_model.py

3. Predict
python predict.py

## Outputs

data/mining_dataset.csv
models/npv_regressor.pkl
models/feasibility_classifier.pkl
models/scaler.pkl

## Author
Zohib Khan# AI-Mining-Feasibility-Intelligence
