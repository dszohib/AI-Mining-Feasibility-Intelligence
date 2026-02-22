import joblib


def predict_mining_project(features):

    reg = joblib.load("models/npv_regressor.pkl")
    clf = joblib.load("models/feasibility_classifier.pkl")
    scaler = joblib.load("models/scaler.pkl")

    features_scaled = scaler.transform([features])

    npv_prediction = reg.predict(features_scaled)[0]
    feasibility_prediction = clf.predict(features_scaled)[0]

    return npv_prediction, feasibility_prediction


if __name__ == "__main__":

    sample_project = [
        2.5,        # ore_grade %
        20000000,   # reserve_size
        60,         # extraction_cost
        150,        # commodity_price
        0.4,        # political_risk_index
        0.7         # infrastructure_score
    ]

    npv, feasible = predict_mining_project(sample_project)

    print("Predicted NPV:", npv)
    print("Feasible:", bool(feasible))