import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(path):

    df = pd.read_csv(path)

    X = df[[
        "ore_grade",
        "reserve_size",
        "extraction_cost",
        "commodity_price",
        "political_risk_index",
        "infrastructure_score"
    ]]

    y_reg = df["npv"]
    y_class = df["feasible"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_reg_train, y_reg_test, y_class_train, y_class_test = train_test_split(
        X_scaled,
        y_reg,
        y_class,
        test_size=0.2,
        random_state=42
    )

    return X_train, X_test, y_reg_train, y_reg_test, y_class_train, y_class_test, scaler