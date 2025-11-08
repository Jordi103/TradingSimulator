import pandas as pd
import matplotlib.pyplot as plt
import datetime as dt
import logging

logging.basicConfig(level=logging.INFO)

class MarketData(pd.DataFrame):
    """
    This class contains all data or references to data needed to
    watch a portfolio evolve over time. It contains the tickers and,
    for each ticker, the historical data (OHLCV) on it
    """

    def get_tickers(self):
        return self.columns.to_list()

    def get_tickers_price(self, datetime: dt.datetime, ticker: str):
        return self.loc[datetime, ticker]

    def plot_data(self, tickers: list = None, start_date: dt.datetime = None, end_date: dt.datetime = None):
        if tickers is None:
            tickers = self.get_tickers()
        full_data = self[tickers]
        if start_date is None:
            start_date = full_data.index[0]
        if end_date is None:
            end_date = full_data.index[-1]
        full_data[(full_data.index >= start_date) & (full_data.index <= end_date)].plot()
        plt.title(f"Data between {start_date} and {end_date}")
        plt.show()

class TradingAccount:
    """
    This class contains the positions in the different assets. There must
    a list of stocks, and each stock must have a corresponding number(float)
    which represents the position of the stock at each point in time.

    self.positions is a list of dicts
    """
    def __init__(self,
                 market_data: MarketData,
                 cash: float = 10000):
        self.market_data = market_data
        self.cash = cash
        self.leverage = 0
        self.short_selling_allowed = False
        self.borrowing_money_allowed = False
        self.max_leverage = -1000
        self.max_borrowing = -1000

    def add_cash(self, cash: float):
        self.cash += cash

    def reset_cash(self):
        self.cash = 10000

    def process_order_list(self, order_list: pd.DataFrame,
                           start_date: dt.datetime = None,
                           end_date: dt.datetime = None):
        """
        :param end_date:
        :param start_date:
        :param order_list: three column dataframe: datetime, ticker, quantity, type(buy/sell
        :return:
        """
        # dates must be business days, not all days
        # Since business days depend on country, they depend on price data
        prices = self.market_data
        dates = prices.index
        if start_date is None:
            start_date = dates.min()
        if end_date is None:
            end_date = dates.max()
        # restrict prices and dates between start_date and end_date
        dates = dates[(dates > start_date) & (dates < end_date)]
        prices = prices.loc[dates, order_list['ticker'].unique()]
        # redefine start_dates, end_date within bounds
        #start_date, end_date = dates.min(), dates.max()
        portfolio_values = pd.DataFrame(0, index = dates, columns = order_list['ticker'].unique())
        portfolio_positions = pd.DataFrame(0, index = dates, columns = order_list['ticker'].unique())

        # assert book orders are between dates
        for date in order_list['datetime'].to_list():
            if date not in dates.to_list():
                logging.warning(f"Date {date} out of range. Order will not be executed.")

        def buy(datetime, ticker, quantity):
            price = self.market_data.get_tickers_price(datetime, ticker)
            if self.cash < quantity*price:
                if self.short_selling_allowed and self.cash - quantity*price > self.max_borrowing:
                    portfolio_positions.loc[datetime, ticker] += quantity
                    self.cash -= quantity*price
                else:
                    logging.info(f"Could not buy {quantity} shares of {ticker} at {price:.2f} in {datetime}.")
                    logging.info("Not enough cash or leverage to buy.")
            else:
                portfolio_positions.loc[datetime, ticker] += quantity
                self.cash -= quantity * price


        def sell(datetime, ticker, quantity):
            price = self.market_data.get_tickers_price(datetime, ticker)
            position = portfolio_positions.loc[date, ticker]
            new_possible_position = position - quantity
            if new_possible_position < 0:
                if self.short_selling_allowed and new_possible_position * price > self.max_leverage:
                    portfolio_positions.loc[date, ticker] = new_possible_position
                    self.cash += quantity * price
                else:
                    logging.info(f"Could not sell {quantity} shares of {ticker} at {price:.2f} in {datetime}.")
                    logging.info("Too much debt.")
            # sell
            else:
                portfolio_positions.loc[date, ticker] -= quantity
                self.cash += quantity * price


        for i, date in enumerate(dates):
            if date in order_list['datetime'].to_list():
                ix = order_list['datetime'] == date
                ix = ix[ix].index
                for j in ix:
                    datetime = order_list['datetime'].iloc[j]
                    ticker = order_list['ticker'].iloc[j]
                    quantity = order_list['quantity'].iloc[j]
                    type = order_list['type'].iloc[j]
                    if type == 'buy':
                        buy(datetime, ticker, quantity)
                    if type == 'sell':
                        sell(datetime, ticker, quantity)

            portfolio_values.iloc[i] = portfolio_positions.iloc[i] * prices.iloc[i]
            if i < len(dates) - 1:
                portfolio_positions.iloc[i+1] = portfolio_positions.iloc[i]

        return portfolio_values, portfolio_positions


    def order_list_from_predictions(self, predictions: pd.DataFrame, criterion: str = 'simple', threshold: int = 0.3):
        """
        Create an order list with columns ['datetime', 'ticker', 'quantity', 'type']
        from a predictions dataframe with columns
        ['predicted_datetime', 'prediction_datetime', 'ticker', 'predicted_proba'].
        The  are the date the stock either goes up or down.
        predicted_proba are probabilities that the stock goes up.
        If we predict the price is going down, we sell, if we predict the price is going up,
        we buy.
        :param predictions:
        :param criterion:
        :param threshold:
        :return: order_list
        """
        relevant_ix = abs(predictions['predicted_proba'] - 0.5) > threshold
        predictions_relevant = predictions.loc[relevant_ix]
        portfolio_positions = pd.DataFrame(0,
                                           index=predictions_relevant['current_datetime'],
                                           columns=predictions_relevant['ticker'].unique())
        order_list_list = []
        if criterion not in ['kelly', 'simple']:
            logging.error(f"Criterion {criterion} not supported.")
            return None

        if criterion == 'kelly':
            for i, date_current in enumerate(predictions_relevant['current_datetime']):
                print("cash",i,  self.cash)
                date_predicted = predictions_relevant['predicted_datetime'].iloc[i]
                ticker = predictions_relevant['ticker'].iloc[i]
                predicted_proba = predictions_relevant['predicted_proba'].iloc[i]
                price_current = self.market_data.get_tickers_price(date_current, ticker)
                p = predicted_proba
                q = 1 - predicted_proba
                g = threshold
                l = threshold
                f = p / l - q / g
                # Maybe factor this in terms of buy and sell functions, as in process_order_list
                if f > 0:
                    # buy
                    quantity = (self.cash * f) / price_current
                    if self.cash < quantity * price_current:
                        if self.short_selling_allowed and self.cash - quantity * price_current > self.max_borrowing:
                            print("buying")
                            self.cash -= quantity * price_current
                            portfolio_positions.loc[date_current, ticker] += quantity
                            order_list_list.append([date_predicted, ticker, quantity, 'buy'])
                    else:
                        print("buying")
                        self.cash -= quantity * price_current
                        portfolio_positions.loc[date_current, ticker] += quantity
                        order_list_list.append([date_predicted, ticker, quantity, 'buy'])

                if f < 0:
                    # sell
                    quantity = -(self.cash * f) / price_current # this is positive
                    new_possible_position = portfolio_positions.loc[date_current, ticker] + quantity
                    if new_possible_position < self.max_leverage:
                        if self.short_selling_allowed and new_possible_position * price_current > self.max_leverage:
                            self.cash += quantity * price_current
                            portfolio_positions.loc[date_current, ticker] -= quantity
                            order_list_list.append([date_predicted, ticker, quantity, 'sell'])
                    else:
                        self.cash += quantity * price_current
                        portfolio_positions.loc[date_current, ticker] -= quantity
                        order_list_list.append([date_predicted, ticker, quantity, 'sell'])

        if criterion == 'simple':
            for i, date_current in enumerate(predictions_relevant['current_datetime']):
                ticker = predictions_relevant['ticker'].iloc[i]
                if predictions_relevant['predicted_proba'].iloc[i] - 0.5 > threshold:
                    order_list_list.append([date_current, ticker, 1, 'buy'])
                if predictions_relevant['predicted_proba'].iloc[i] - 0.5 < -threshold:
                    order_list_list.append([date_current, ticker, 1, 'sell'])

        order_list = pd.DataFrame(order_list_list, columns = ['datetime', 'ticker', 'quantity', 'type'])
        return order_list