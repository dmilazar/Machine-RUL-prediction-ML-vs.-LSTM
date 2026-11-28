import numpy as np


def rmse(y_true, y_pred):
    """RMSE (Root Mean Squared Error) is a single number that says how far off model
    predictions are on average, in the same units as the target variable. 
    In this case target is cycles (RUL - remaining cycles until machine failure). 
    An RMSE of 15 means predictions are usually about 15 cycles off.
    RMSE is a common metric for regression problems."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


"""NASA score is the official scoring function from the C-MAPSS challenge.
Like RMSE it measures prediction error, with two differences: late predictions
are punished more than early ones, and big errors are punished exponentially.
Why late is worse: with d = predicted − true:
d < 0, early: you predict failure sooner than it happens. You do maintenance too early,
which wastes some money but is safe.
d > 0, late: you predict more life than the engine has. It can fail before you act, which is dangerous."""


def nasa_score(y_true, y_pred):
    """The function handles this by dividing by 13 for early errors and 10 for late ones. 
    A smaller divisor makes the penalty grow faster"""
    d = np.asarray(y_pred) - np.asarray(y_true)
    s = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)
    return float(np.sum(s))


def evaluate(y_true, y_pred, name="model"):
    """RMSE gives the typical error in cycles, and the NASA score shows whether the model makes dangerous late predictions.
    Helper that reports both"""
    r, s = rmse(y_true, y_pred), nasa_score(y_true, y_pred)
    print(f"{name:>12} | RMSE: {r:6.2f} | NASA score: {s:9.1f}")
    return {"rmse": r, "score": s}
