import os
import numpy as np
import pandas as pd


def generate_data(n_samples=1000):

    records = []

    for _ in range(n_samples):

        ore_grade = np.random.uniform(0.5, 5.0)  # %
        reserve_size = np.random.uniform(1e6, 1e8)  # tons
        extraction_cost = np.random.uniform(20, 120)  # $ per ton
        commodity_price = np.random.uniform(50, 250)  # $ per ton
        political_risk_index = np.random.uniform(0, 1)
        infrastructure_score = np.random.uniform(0, 1)

        revenue = reserve_size * ore_grade * commodity_price
        cost = reserve_size * extraction_cost

        npv = (
            revenue - cost
            - political_risk_index * 1e7
            + infrastructure_score * 5e6
        )

        feasible = 1 if npv > 0 else 0

        records.append([
            ore_grade,
            reserve_size,
            extraction_cost,
            commodity_price,
            political_risk_index,
            infrastructure_score,
            npv,
            feasible
        ])

    columns = [
        "ore_grade",
        "reserve_size",
        "extraction_cost",
        "commodity_price",
        "political_risk_index",
        "infrastructure_score",
        "npv",
        "feasible"
    ]

    return pd.DataFrame(records, columns=columns)


if __name__ == "__main__":

    os.makedirs("data", exist_ok=True)

    df = generate_data()
    df.to_csv("data/mining_dataset.csv", index=False)

    print("Mining dataset generated successfully.")