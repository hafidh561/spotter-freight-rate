import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

LANE = ["distance", "equipment", "weight", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
MARKET = ["log_market", "days", "quarter_end_day"]

train = pd.read_csv("data/train_test.csv", parse_dates=["date"])
validation = pd.read_csv("data/validation.csv", parse_dates=["date"])
december = pd.read_csv("data/december_chart_inputs.csv", parse_dates=["date"])
everything = pd.concat([train, validation])
daily_market = everything.groupby("date")["market_index"].mean()
coords = everything.groupby("pickup")[["pickup_lat", "pickup_lon"]].first()


def prepare(df):
    df = df.copy()
    df["weight"] = df["weight"].abs()  # negative weights are sign errors
    df["equipment"] = df["equipment"].map({"Dry Van": 0, "Flatbed": 1, "Reefer": 2})
    df["log_market"] = np.log(df["market_index"].fillna(df["date"].map(daily_market)))
    df["days"] = (df["date"] - pd.Timestamp("2025-01-01")).dt.days  # slow upward trend
    df["quarter_end_day"] = df["date"].dt.day * df["date"].dt.month.isin([3, 6, 9, 12])  # quarter-end ramp
    return df


def is_normal(df):
    # ~1.4% of rates are ~0.3x or ~3.6x the rate per mile of similar loads (same equipment, similar distance).
    per_mile = df["posted_rate"] / df["distance"]
    typical = per_mile.groupby([pd.qcut(df["distance"], 20), df["equipment"]], observed=True).transform("median")
    return (per_mile / typical).between(0.6, 1.5)


def fit(df):
    df = df[is_normal(df)]  # cleaning sees only the rows it trains on
    # Linear part: market level and time. Tree part: everything about the load itself.
    market = LinearRegression().fit(df[MARKET], np.log(df["posted_rate"]))
    rest = np.log(df["posted_rate"]) - market.predict(df[MARKET])
    load = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(df[LANE], rest)
    return market, load


def predict(models, df):
    market, load = models
    return np.exp(market.predict(df[MARKET]) + load.predict(df[LANE])).round(2)


# Validate on later months, like the real task: train Jan-Aug, test every Sep-Oct row (bad rates included).
data = prepare(train)
test = data[data["date"] >= "2025-09-01"]
error = (predict(fit(data[data["date"] < "2025-09-01"]), test) - test["posted_rate"]).abs()
print(f"Holdout Sep-Oct MAE: all rows ${error.mean():.2f}, normal rates ${error[is_normal(test)].mean():.2f}")

models = fit(data)
validation["predicted_rate"] = predict(models, prepare(validation))
validation[["load_id", "predicted_rate"]].to_csv("validation_predictions.csv", index=False)

# December rows have no coordinates or market index: take them by city name and date.
features = december.assign(market_index=np.nan,
                           pickup_lat=coords.loc[december["pickup"], "pickup_lat"].values,
                           pickup_lon=coords.loc[december["pickup"], "pickup_lon"].values,
                           delivery_lat=coords.loc[december["delivery"], "pickup_lat"].values,
                           delivery_lon=coords.loc[december["delivery"], "pickup_lon"].values)
december["predicted_rate"] = predict(models, prepare(features))
december.to_csv("data/december_chart_inputs.csv", index=False, date_format="%Y-%m-%d")
