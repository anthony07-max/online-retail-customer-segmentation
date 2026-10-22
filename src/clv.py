"""Minimal BG/NBD (Fader, Hardie & Lee 2005) and Gamma-Gamma (Fader, Hardie & Lee 2005b) models with scipy.

Implemented from the published likelihoods so the project has no dependency on unmaintained CLV libraries.
Time unit: weeks. x = repeat purchase days, t_x = weeks between first and last purchase, T = weeks since first purchase.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, hyp2f1


def summarise(tx: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    """Customer summary from transactions up to `end`, using distinct purchase days (as in standard CLV practice)."""
    t = tx[tx.invoice_date <= end].copy()
    t["day"] = t.invoice_date.dt.normalize()
    daily = t.groupby(["customer_id", "day"]).revenue.sum().reset_index()
    g = daily.groupby("customer_id")
    first, last, n = g.day.min(), g.day.max(), g.day.size()
    # monetary value = mean value of repeat purchase days (first purchase excluded)
    daily["rank"] = g.day.rank(method="first")
    rep = daily[daily["rank"] > 1].groupby("customer_id").revenue.mean()
    s = pd.DataFrame({"x": n - 1, "t_x": (last - first).dt.days / 7, "T": (end.normalize() - first).dt.days / 7})
    s["m"] = rep.reindex(s.index).fillna(0.0)
    return s


def _bgnbd_ll(params, x, tx, T):
    r, alpha, a, b = np.exp(params)
    A1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
    A2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
    A3 = -(r + x) * np.log(alpha + T)
    A4 = np.where(x > 0, np.log(a) - np.log(np.maximum(b + x - 1, 1e-10)) - (r + x) * np.log(alpha + tx), -np.inf)
    return -np.sum(A1 + A2 + np.logaddexp(A3, A4))


def fit_bgnbd(s: pd.DataFrame) -> dict:
    res = minimize(_bgnbd_ll, np.log([0.5, 5.0, 0.5, 2.0]), args=(s.x.values, s.t_x.values, s["T"].values),
                   method="Nelder-Mead", options={"maxiter": 20000, "xatol": 1e-8, "fatol": 1e-8})
    r, alpha, a, b = np.exp(res.x)
    return {"r": r, "alpha": alpha, "a": a, "b": b, "ll": -res.fun}


def bgnbd_expected(p: dict, s: pd.DataFrame, t: float) -> np.ndarray:
    r, alpha, a, b = p["r"], p["alpha"], p["a"], p["b"]
    x, tx, T = s.x.values, s.t_x.values, s["T"].values
    z = t / (alpha + T + t)
    num = (a + b + x - 1) / (a - 1) * (1 - ((alpha + T) / (alpha + T + t)) ** (r + x) * hyp2f1(r + x, b + x, a + b + x - 1, z))
    with np.errstate(divide="ignore", invalid="ignore"):
        extra = a / (b + x - 1) * ((alpha + T) / (alpha + tx)) ** (r + x)
    den = 1 + np.where(x > 0, extra, 0.0)
    return num / den


def prob_alive(p: dict, s: pd.DataFrame) -> np.ndarray:
    r, alpha, a, b = p["r"], p["alpha"], p["a"], p["b"]
    x, tx, T = s.x.values, s.t_x.values, s["T"].values
    with np.errstate(divide="ignore", invalid="ignore"):
        pa = 1 / (1 + a / (b + x - 1) * ((alpha + T) / (alpha + tx)) ** (r + x))
    return np.where(x > 0, pa, 1.0)


def _gg_ll(params, x, m):
    p, q, v = np.exp(params)
    return -np.sum(gammaln(p * x + q) - gammaln(p * x) - gammaln(q) + q * np.log(v)
                   + (p * x - 1) * np.log(m) + p * x * np.log(x) - (p * x + q) * np.log(x * m + v))


def fit_gamma_gamma(s: pd.DataFrame) -> dict:
    r = s[(s.x > 0) & (s.m > 0)]
    res = minimize(_gg_ll, np.log([2.0, 3.0, 100.0]), args=(r.x.values, r.m.values), method="Nelder-Mead",
                   options={"maxiter": 20000})
    p, q, v = np.exp(res.x)
    return {"p": p, "q": q, "v": v}


def gg_expected_value(g: dict, s: pd.DataFrame) -> np.ndarray:
    p, q, v = g["p"], g["q"], g["v"]
    pop_mean = p * v / (q - 1)
    x, m = s.x.values, s.m.values
    return np.where(x > 0, (p * (v + x * m)) / (p * x + q - 1), pop_mean)
