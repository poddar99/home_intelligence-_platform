"""Stage 8 - weekly demand forecasting per category: LightGBM (recursive, 12-week horizon) vs seasonal-naive vs moving average."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .utils import RES, SEED, load_df, log_metrics

try:
    import lightgbm as lgb
except Exception:
    lgb = None

H, TOP = 12, 5


def _row(y, t, week, cat):
    lags = [y[t - k] if t - k >= 0 else np.nan for k in (1, 2, 3, 4, 52)]
    roll = np.nanmean(y[max(0, t - 4):t]) if t > 0 else np.nan
    return lags + [roll, np.sin(2 * np.pi * week / 52), np.cos(2 * np.pi * week / 52), cat]


COLS = ["lag1", "lag2", "lag3", "lag4", "lag52", "roll4", "sin_w", "cos_w", "cat"]


def mape(a, f):
    a, f = np.asarray(a, float), np.asarray(f, float); m = a > 0
    return float(np.mean(np.abs(a[m] - f[m]) / a[m]) * 100)


def run(args):
    inter, items = load_df("interactions"), load_df("items")
    d = inter.merge(items[["item_id", "category"]], on="item_id")
    top = d.category.value_counts().head(TOP).index
    d = d[d.category.isin(top)].assign(week=lambda x: x.ts.dt.to_period("W").dt.start_time)
    panel = d.groupby(["category", "week"]).size().unstack(0).fillna(0).iloc[1:-1]   # drop partial first/last weeks
    T = len(panel); cutoff = T - H
    if cutoff < 20:
        print("[forecast] not enough weekly history -> skipped"); log_metrics("forecast", {"skipped": True}); return
    cats = list(panel.columns); weeks = panel.index.isocalendar().week.to_numpy()
    series = {c: panel[c].to_numpy(float) for c in cats}
    rows, ys = [], []
    for ci, c in enumerate(cats):
        y = series[c]
        for t in range(4, cutoff):
            rows.append(_row(y, t, weeks[t], ci)); ys.append(y[t])
    Xtr = pd.DataFrame(rows, columns=COLS); ytr = np.array(ys)
    if lgb is not None:
        model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=5, random_state=SEED, verbose=-1)
    else:
        from sklearn.ensemble import HistGradientBoostingRegressor
        model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED)
    model.fit(Xtr, ytr)
    res, out = {"LightGBM": [], "seasonal_naive": [], "moving_avg_4w": []}, {}
    truth = []
    for ci, c in enumerate(cats):
        y = series[c].copy(); hist = y[:cutoff].copy().tolist(); preds = []
        for h in range(H):
            t = cutoff + h; arr = np.array(hist + [0.0])
            p = max(0.0, float(model.predict(pd.DataFrame([_row(arr, t, weeks[t], ci)], columns=COLS))[0])); hist.append(p); preds.append(p)
        truth.append(y[cutoff:]); res["LightGBM"].append(np.array(preds))
        res["seasonal_naive"].append(np.array([y[cutoff + h - 52] if cutoff + h - 52 >= 0 else y[cutoff - 1] for h in range(H)]))
        res["moving_avg_4w"].append(np.repeat(y[cutoff - 4:cutoff].mean(), H))
        out[c] = (y[cutoff:], preds)
    A = np.concatenate(truth)
    rep = {name: {"MAPE_pct": mape(A, np.concatenate(v)), "RMSE": float(np.sqrt(np.mean((A - np.concatenate(v)) ** 2)))} for name, v in res.items()}
    rep.update(horizon_weeks=H, categories=[str(c) for c in cats])
    try:
        from prophet import Prophet
        pr = []
        for c in cats:
            df = pd.DataFrame({"ds": panel.index[:cutoff], "y": series[c][:cutoff]})
            m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False).fit(df)
            pr.append(m.predict(pd.DataFrame({"ds": panel.index[cutoff:]}))["yhat"].clip(lower=0).to_numpy())
        rep["Prophet"] = {"MAPE_pct": mape(A, np.concatenate(pr)), "RMSE": float(np.sqrt(np.mean((A - np.concatenate(pr)) ** 2)))}
    except Exception:
        pass
    print("[forecast]", {k: round(v["MAPE_pct"], 1) for k, v in rep.items() if isinstance(v, dict)}, "MAPE%")
    log_metrics("forecast", rep)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, len(cats), figsize=(4 * len(cats), 3), sharey=False)
        for a, c in zip(np.atleast_1d(ax), cats):
            a.plot(panel.index[-40:], panel[c].to_numpy()[-40:], label="actual"); a.plot(panel.index[cutoff:], out[c][1], "--", label="LightGBM"); a.set_title(str(c)[:22]); a.tick_params(axis="x", rotation=45)
        plt.tight_layout(); (RES / "eda").mkdir(exist_ok=True); plt.savefig(RES / "eda" / "forecast.png", dpi=110); plt.close()
    except Exception:
        pass
