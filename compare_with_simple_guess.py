"""Is the Amazon price model better than guessing "same price as today"?

Needs the table called "dataset" from notebook 02. Save it there first with
    dataset.to_csv("predictData.csv", index=False)
and then run:
    python compare_with_simple_guess.py predictData.csv
"""
import sys

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["Open", "High", "Low", "Volume", "sentiment_label", "MA7", "MA20", "MACD", "EMA"]

data = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "predictData.csv")
next_close = data["Close"].shift(-1).iloc[:-1]
data = data.iloc[:-1]
no_tweets = [c for c in FEATURES if c != "sentiment_label"]


def report(name, train, test):
    print(f"\n{name} ({len(test)} test days)        MAE   RMSE")
    for label, columns in (("Model with tweets", FEATURES), ("Model without tweets", no_tweets)):
        model = make_pipeline(StandardScaler(), LinearRegression())
        predicted = model.fit(data.loc[train, columns], next_close[train]).predict(data.loc[test, columns])
        show(label, next_close[test], predicted)
    show("Same price as today", next_close[test], data.loc[test, "Close"])


def show(label, real, predicted):
    print(f"  {label:<24} {mean_absolute_error(real, predicted):5.2f}  {root_mean_squared_error(real, predicted):5.2f}")


train, test = train_test_split(data.index, test_size=0.2, random_state=42)  # same split as the notebook
report("Random days", train, test)
cut = int(len(data) * 0.8)
report("Last days only", data.index[:cut], data.index[cut:])
