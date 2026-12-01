"""
Machine-learning benchmarks for the KGA-Net article: XGBoost, LightGBM and a GAM.

Same protocol as kga_net.py: same data and abnormal-month cleaning, recording lag 1,
rolling 12-month forecasts from the end of each year, climatology weather in the test
year, level shifts 2021-2023 in the extended analysis, scores against the recorded volumes.

Run it from the menu of kga_net.py (choice 11 runs it automatically) or alone:
    python benchmarks_ml.py
It needs the KGA-Net result folders kga_final_main_climatology and
kga_final_extended_climatology (choice 10) for the Diebold-Mariano tests against KGA-Net.
Results go to the folder benchmarks_ml.
"""
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kga_net as K  # noqa: E402

OUT = "benchmarks_ml"
SEED = 0
ANALYSES = {
    "main": dict(end="2020-12", anomaly_years=[], test_years=[2016, 2017, 2018, 2019, 2020],
                 kga_dir="kga_final_main_climatology", label="Main analysis, 2016-2020"),
    "extended": dict(end=None, anomaly_years=[2021, 2022, 2023], test_years=[2024, 2025],
                     kga_dir="kga_final_extended_climatology", label="Extended analysis, 2024-2025"),
}
XGB_GRID = [dict(max_depth=d, learning_rate=lr, min_child_weight=w)
            for d in (2, 3) for lr in (0.03, 0.1) for w in (1, 3)]
LGB_GRID = [dict(num_leaves=nl, learning_rate=lr, min_child_samples=m)
            for nl in (4, 8) for lr in (0.03, 0.1) for m in (5, 10)]
GAM_ALPHAS = [0.01, 0.1, 1.0, 10.0]


# ---------------------------------------------------------------------------- setup
def ensure(packages):
    """Install the missing packages for THIS Python (one time only)."""
    missing = []
    for imp, pipname in packages:
        try:
            __import__(imp)
        except ImportError:
            missing.append(pipname)
    if missing:
        print("Installing " + ", ".join(missing) + " for " + sys.executable + " (one time only)...")
        subprocess.run([sys.executable, "-m", "pip", "install", *missing])


def find_data():
    for name in K.DATA_NAMES:
        if os.path.exists(name):
            return name
    sys.exit("Data file not found. Put benchmarks_ml.py next to kga_net.py and the data.")


def load(cfg):
    args = SimpleNamespace(data=find_data(), shocks="shock_features_monthly_2008_2025.csv", start=None,
                           end=cfg["end"], target="water_consumption", pop_column="pop_tanger_commune",
                           billing_lag=1, weather_window=1, marhaba=False,
                           anomaly_years=cfg["anomaly_years"], no_day_adjust=False)
    rep = []
    df, X, y, vol, _ = K.load_data(args, rep)
    flagged, _, log_neigh = K.detect_billing_spikes(y, X)
    y = y.copy()
    y[flagged] = log_neigh[flagged]               # same cleaned history as KGA-Net
    shift = np.zeros(len(y), dtype=bool)
    for k in X:
        if k.startswith("shift_"):
            shift |= X[k] > 0
    return df, X, y, vol, flagged, shift


def climatology(X, df, train, test):
    Xf = {k: v.copy() for k, v in X.items()}
    for key in ("temp", "rain"):
        clim = pd.Series(X[key][train]).groupby(df["month"].values[train]).mean()
        Xf[key][test] = clim.reindex(df["month"].values[test]).values
    return Xf


# ---------------------------------------------------------------------------- tree models
def base_index(j, shift):
    """Same month of the last normal year before j (the seasonal-naive rule)."""
    b = j - 12
    while b >= 0 and shift[b]:
        b -= 12
    return b


FEATURES = ["month", "sin1", "cos1", "gap_years", "d_logpop", "temp", "d_temp", "rain", "d_rain",
            "ramadan", "ramadan_base", "eid_fitr", "eid_fitr_base", "eid_adha", "eid_adha_base",
            "covid", "covid_base", "drought", "drought_base", "previous_change"]
GROUPS = {"Calendar month": ["month", "sin1", "cos1"], "Population": ["d_logpop", "gap_years"],
          "Temperature": ["temp", "d_temp"], "Rainfall": ["rain", "d_rain"],
          "Ramadan": ["ramadan", "ramadan_base"],
          "Eids": ["eid_fitr", "eid_fitr_base", "eid_adha", "eid_adha_base"],
          "COVID-19 and drought": ["covid", "covid_base", "drought", "drought_base"],
          "Previous year-on-year change": ["previous_change"]}


def tree_row(j, b, Xj, X, y, df, shift):
    b2 = base_index(b, shift) if b >= 12 else -1
    return [df["month"].values[j], X["sin1"][j], X["cos1"][j], (j - b) / 12,
            X["logpop"][j] - X["logpop"][b],
            Xj["temp"][j], Xj["temp"][j] - X["temp"][b], Xj["rain"][j], Xj["rain"][j] - X["rain"][b],
            X["ramadan"][j], X["ramadan"][b], X["eid_fitr"][j], X["eid_fitr"][b],
            X["eid_adha"][j], X["eid_adha"][b],
            X["covid_lockdown"][j], X["covid_lockdown"][b],
            X["drought_restriction_intensity"][j], X["drought_restriction_intensity"][b],
            (y[b] - y[b2]) if b2 >= 0 else np.nan]


def tree_set(idx, Xsrc, X, y, df, shift, allowed):
    rows, tgt, base, kept = [], [], [], []
    for j in idx:
        if shift[j]:
            continue
        b = base_index(j, shift)
        if b < 0 or int(b) not in allowed or not np.isfinite(y[b]):
            continue
        rows.append(tree_row(j, b, Xsrc, X, y, df, shift))
        tgt.append(y[j] - y[b] if np.isfinite(y[j]) else np.nan)
        base.append(b)
        kept.append(j)
    return pd.DataFrame(rows, columns=FEATURES), np.array(tgt), np.array(base, dtype=int), np.array(kept, dtype=int)


def make_tree(kind, params):
    if kind == "xgboost":
        import xgboost as xgb
        return xgb.XGBRegressor(n_estimators=300, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                                random_state=SEED, n_jobs=1, **params)
    import lightgbm as lgb
    return lgb.LGBMRegressor(n_estimators=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                             random_state=SEED, n_jobs=1, verbose=-1, **params)


def tree_forecast(kind, train, test, X, y, df, shift, vol):
    """Tune on the last normal training year, refit on the whole window, forecast the test year."""
    grid = XGB_GRID if kind == "xgboost" else LGB_GRID
    years = df["year"].values
    normal_years = sorted({int(v) for v in years[train][~shift[train]]})
    val_year = normal_years[-1]
    tr_v = train[years[train] < val_year]
    va = train[years[train] == val_year]
    Xv = climatology(X, df, tr_v, va)
    allowed_v = set(int(v) for v in tr_v)
    Ftr, ttr, _, _ = tree_set(tr_v, X, X, y, df, shift, allowed_v)
    Fva, _, bva, jva = tree_set(va, Xv, X, y, df, shift, allowed_v)
    best, best_err = grid[0], np.inf
    for params in grid:
        m = make_tree(kind, params).fit(Ftr, ttr)
        pred = np.exp(y[bva] + m.predict(Fva)) * df["div_days"].values[jva]
        act = vol[jva]
        err = np.nanmean(np.abs(pred - act) / act)
        if err < best_err:
            best, best_err = params, err
    allowed = set(int(v) for v in train)
    Xf = climatology(X, df, train, test)
    Ftr, ttr, _, _ = tree_set(train, X, X, y, df, shift, allowed)
    Fte, _, bte, jte = tree_set(test, Xf, X, y, df, shift, allowed)
    model = make_tree(kind, best).fit(Ftr, ttr)
    out = pd.Series(np.nan, index=test)
    out[jte] = np.exp(y[bte] + model.predict(Fte)) * df["div_days"].values[jte]
    if out.isna().any():          # no usable base month: fall back on the seasonal naive
        sn = np.exp(K.seasonal_naive(y, test, skip=shift)) * df["div_days"].values[test]
        out = out.fillna(pd.Series(sn, index=test))
    return out.values, best, model, Ftr


# ---------------------------------------------------------------------------- GAM
def gam_design(X, df, idx, Xsrc=None):
    Xsrc = X if Xsrc is None else Xsrc
    cols = {"month": df["month"].values[idx].astype(float), "temp": Xsrc["temp"][idx],
            "rain": Xsrc["rain"][idx], "logpop": X["logpop"][idx], "ramadan": X["ramadan"][idx],
            "eid_fitr": X["eid_fitr"][idx], "eid_adha": X["eid_adha"][idx],
            "covid": X["covid_lockdown"][idx], "drought": X["drought_restriction_intensity"][idx]}
    for k in X:
        if k.startswith("shift_"):
            cols[k] = X[k][idx]
    return pd.DataFrame(cols)


def make_gam(columns, alpha):
    """Additive model: cyclic spline in month, splines in temperature and rainfall, linear terms for
    the other drivers; penalised (ridge) B-spline coefficients."""
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import SplineTransformer, StandardScaler
    linear = [c for c in columns if c not in ("month", "temp", "rain")]
    ct = ColumnTransformer([
        ("month", SplineTransformer(knots=np.linspace(0.5, 12.5, 7).reshape(-1, 1), degree=3,
                                    extrapolation="periodic"), ["month"]),
        ("temp", SplineTransformer(n_knots=5, degree=3, extrapolation="linear"), ["temp"]),
        ("rain", SplineTransformer(n_knots=5, degree=3, extrapolation="linear"), ["rain"]),
        ("linear", StandardScaler(), linear)])
    return Pipeline([("design", ct), ("ridge", Ridge(alpha=alpha))])


def gam_forecast(train, test, X, y, df, shift, vol):
    years = df["year"].values
    normal_years = sorted({int(v) for v in years[train][~shift[train]]})
    val_year = normal_years[-1]
    tr_v = train[years[train] < val_year]
    va = train[years[train] == val_year]
    Xv = climatology(X, df, tr_v, va)
    best, best_err = GAM_ALPHAS[0], np.inf
    D = gam_design(X, df, tr_v)
    for a in GAM_ALPHAS:
        m = make_gam(D.columns, a).fit(D, y[tr_v])
        pred = np.exp(m.predict(gam_design(X, df, va, Xv))) * df["div_days"].values[va]
        err = np.nanmean(np.abs(pred - vol[va]) / vol[va])
        if err < best_err:
            best, best_err = a, err
    Xf = climatology(X, df, train, test)
    D = gam_design(X, df, train)
    m = make_gam(D.columns, best).fit(D, y[train])
    return np.exp(m.predict(gam_design(X, df, test, Xf))) * df["div_days"].values[test], best


# ---------------------------------------------------------------------------- one analysis
def population_check(df):
    p = df["pop_tanger_commune"].astype(float)
    inner = (df["year"] >= 2015) & (df["year"] <= 2023)
    d_lin = p.diff()[inner].std() / abs(p.diff()[inner].mean())
    d_log = np.log(p).diff()[inner].std() / abs(np.log(p).diff()[inner].mean())
    if min(d_lin, d_log) > 0.05:
        return "population: monthly steps are not constant between censuses (check the method)"
    return ("population: constant growth RATE between censuses (geometric interpolation)" if d_log < d_lin
            else "population: constant monthly INCREASE between censuses (linear interpolation)")


def run_analysis(name, cfg, rep):
    df, X, y, vol, flagged, shift = load(cfg)
    ok = np.isfinite(y)
    rows, fc_rows, params_used = [], [], []
    last = {}
    for Y in cfg["test_years"]:
        train = np.where(ok & (df["year"].values < Y))[0]
        test = np.where(ok & (df["year"].values == Y))[0]
        if len(train) < 96 or len(test) == 0:
            continue
        train = np.arange(train[0], train[-1] + 1)
        train = train[ok[train]]
        scale = np.mean(np.abs(vol[train][12:] - vol[train][:-12]))
        preds = {}
        for kind in ("xgboost", "lightgbm"):
            preds[kind], best, model, Ftr = tree_forecast(kind, train, test, X, y, df, shift, vol)
            params_used.append({"analysis": name, "test_year": Y, "model": kind, **best})
            last[kind] = (model, Ftr)
        preds["gam"], alpha = gam_forecast(train, test, X, y, df, shift, vol)
        params_used.append({"analysis": name, "test_year": Y, "model": "gam", "ridge_alpha": alpha})
        actual = vol[test]
        reg = ~flagged[test]
        for kind, lab in (("xgboost", "XGBoost"), ("lightgbm", "LightGBM"), ("gam", "GAM")):
            rows.append({"year": Y, "model": lab, "months": "all", **K.metrics(actual, preds[kind], scale=scale)})
            if reg.any():
                rows.append({"year": Y, "model": lab, "months": "regular",
                             **K.metrics(actual[reg], preds[kind][reg], scale=scale)})
        for k, j in enumerate(test):
            fc_rows.append({"date": df["date"].iloc[j], "actual": actual[k],
                            **{kind: preds[kind][k] for kind in preds}, "abnormal": int(flagged[j])})
        print(f"  {name}: test year {Y} done")
    res = pd.DataFrame(rows)
    fcs = pd.DataFrame(fc_rows)
    os.makedirs(OUT, exist_ok=True)
    fcs.round(1).to_csv(os.path.join(OUT, f"forecasts_{name}.csv"), index=False)
    res.round(3).to_csv(os.path.join(OUT, f"metrics_by_year_{name}.csv"), index=False)
    overall = (res[res["months"] == "all"].groupby("model").mean(numeric_only=True)
               .drop(columns="year").round(3).sort_values("MAPE_%"))
    overall.to_csv(os.path.join(OUT, f"metrics_overall_{name}.csv"))
    regular = (res[res["months"] == "regular"].groupby("model").mean(numeric_only=True)
               .drop(columns="year").round(3).sort_values("MAPE_%"))

    # MAPE by horizon (= calendar month)
    fcs["h"] = pd.PeriodIndex(fcs["date"], freq="M").month
    hz = {lab: fcs.groupby("h").apply(lambda d, c=c: 100 * np.mean(np.abs(d[c] - d["actual"]) / d["actual"]))
          for c, lab in (("xgboost", "XGBoost"), ("lightgbm", "LightGBM"), ("gam", "GAM"))}
    pd.DataFrame(hz).round(2).to_csv(os.path.join(OUT, f"mape_by_horizon_{name}.csv"))

    rep += ["", "=" * 70, cfg["label"].upper(), "=" * 70,
            "ROLLING EVALUATION, all months (average over test years)", overall.to_string(), "",
            "Regular months only (abnormal months left out of the score)", regular.to_string(), ""]

    # Diebold-Mariano against KGA-Net, and the Table 2 block
    kpath = os.path.join(cfg["kga_dir"], "forecasts.csv")
    if os.path.exists(kpath):
        kg = pd.read_csv(kpath)
        kg["date"] = kg["date"].astype(str)
        m = fcs.merge(kg[["date", "kga_net", "sarima", "seasonal_naive", "kga_sarima_avg"]], on="date")
        e_kga = (m["actual"] - m["kga_net"]).values
        dm_rows = []
        for c, lab in (("xgboost", "XGBoost"), ("lightgbm", "LightGBM"), ("gam", "GAM"),
                       ("sarima", "SARIMA"), ("seasonal_naive", "Seasonal naive"),
                       ("kga_sarima_avg", "KGA-Net + SARIMA average")):
            st, pv = K.dm_test((m["actual"] - m[c]).values, e_kga)
            mape = 100 * np.mean(np.abs(m[c] - m["actual"]) / m["actual"])
            dm_rows.append({"model": lab, "MAPE_%": round(mape, 2), "DM_vs_KGA": round(st, 2),
                            "p_vs_KGA": round(pv, 3)})
        kmape = 100 * np.mean(np.abs(m["kga_net"] - m["actual"]) / m["actual"])
        dm = pd.DataFrame(dm_rows)
        dm.to_csv(os.path.join(OUT, f"dm_vs_kga_{name}.csv"), index=False)
        rep += [f"TABLE 2 BLOCK - {cfg['label']} (KGA-Net with climatology weather: MAPE {kmape:.2f}%)",
                "Negative DM = the model has smaller errors than KGA-Net.", dm.to_string(index=False), ""]
    else:
        rep.append(f"(No {kpath}: run choice 10 of kga_net.py first for the tests against KGA-Net.)")

    # SHAP values of the last XGBoost fit (TreeSHAP built into xgboost)
    import xgboost as xgb
    model, Ftr = last["xgboost"]
    contrib = model.get_booster().predict(xgb.DMatrix(Ftr), pred_contribs=True)[:, :-1]
    imp = pd.Series(np.abs(contrib).mean(axis=0), index=FEATURES)
    grp = pd.Series({g: imp[c].sum() for g, c in GROUPS.items()}).sort_values(ascending=False)
    share = (100 * grp / grp.sum()).round(1)
    share.rename("share_of_mean_abs_SHAP_%").to_csv(os.path.join(OUT, f"shap_xgboost_{name}.csv"))
    rep += ["SHAP, XGBoost fitted on the last training window: share of mean |SHAP| by driver group (%)",
            share.to_string(), ""]
    return params_used, df


def main():
    K.go_to_data_folder()
    ensure([("xgboost", "xgboost"), ("lightgbm", "lightgbm"), ("sklearn", "scikit-learn"),
            ("statsmodels", "statsmodels")])
    K.ensure_headline_runs()       # the tests against KGA-Net need its forecasts
    rep = ["MACHINE-LEARNING BENCHMARKS (XGBoost, LightGBM, GAM) - same protocol as KGA-Net",
           "Recording lag 1, climatology weather in the test year, abnormal months cleaned in training,",
           "scores against the recorded volumes. Trees forecast the change from the same month of the last",
           "normal year; the GAM forecasts the level. Settings tuned on the last normal training year."]
    params, df = [], None
    for name, cfg in ANALYSES.items():
        p_, df = run_analysis(name, cfg, rep)
        params += p_
    rep += ["", population_check(df)]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "chosen_settings.json"), "w") as f:
        json.dump(params, f, indent=1, default=float)
    with open(os.path.join(OUT, "report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(rep) + "\n")
    print("\n".join(rep))
    print(f"\nResults written to the folder '{os.path.abspath(OUT)}'")


if __name__ == "__main__":
    main()
