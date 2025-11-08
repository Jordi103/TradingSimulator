from sympy.physics.units import frequency
import TradingSimulator
import yfinance as yf
import pandas as pd
import numpy as np
import datetime as dt
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

import TradingSimulator as ts


def test_process_order_list():
    tickers = ["ANA.MC", "AENA.MC"]
    data = yf.download(tickers, start=dt.datetime(2019, 1, 1), end=dt.datetime(2020, 12, 31))['Close']
    data.dropna(inplace=True)
    md = ts.MarketData(data)
    ta = ts.TradingAccount(md)
    md.plot_data()
    order_list = pd.DataFrame([
        [dt.datetime(2020,4,7), "ANA.MC", 3.5, "buy"],
        [dt.datetime(2020,6,8), "ANA.MC", 3.5, "sell"],
        [dt.datetime(2020,4,7), "AENA.MC", 1, "buy"],
    ], columns=["datetime", "ticker", "quantity", "type"])

    pv, pp = ta.process_order_list(order_list)
    pv.plot()
    plt.show()

def test_order_list_from_predictions():
    tickers = ["SAN.MC", "BBVA.MC", "CABK.MC", "SAB.MC"]
    data = yf.download(tickers, start=dt.datetime(2019, 1, 1), end=dt.datetime(2020, 12, 31))['Close']
    returns = data.apply(np.log).diff().dropna()

    # y needs to be displaced in time 1 day
    deltatime = 1
    X = returns.drop('CABK.MC', axis=1).iloc[:-deltatime]
    y = returns['CABK.MC'].iloc[deltatime:] > 0
    y = y.apply(lambda x: 1 if x else 0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)
    clf = RandomForestClassifier(random_state=42)
    clf.fit(X_train, y_train)
    # print(classification_report(y_test, clf.predict(X_test)))
    predictions = clf.predict_proba(X_test)[:, 1]
    predictions_df = pd.DataFrame({
        'predicted_datetime': y_test.index,
        'predicted_proba': predictions,
        'current_datetime': X_test.index
    })
    predictions_df['ticker'] = 'CABK.MC'

    md = ts.MarketData(data)
    ta = ts.TradingAccount(md)
    order_list = ta.order_list_from_predictions(predictions_df)
    print(order_list)
    pv, pp = ta.process_order_list(order_list)
    pv.plot()
    plt.show()
    print(ta.cash +  pv.sum(axis=1).iloc[-1])




test_order_list_from_predictions()


