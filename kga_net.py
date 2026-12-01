#!/usr/bin/env python3
"""
KGA-Net v3 - Knowledge-Guided Additive Network for monthly water demand (Tanger, 2008-2025).

Each driver of demand has its own small, interpretable block. All blocks are added in
log form and fitted together by gradient-based optimisation (L-BFGS):

    log(daily volume_t) = base + elasticity * log(population_t)
                        + season(month)                        Fourier, 2 harmonics
                        + heat(temperature)                    3 hinges, forced to only go UP
                        - rain effect * log(1 + rain)          forced to only go DOWN
                        + Ramadan share * (c0 + c1 sin + c2 cos(month))   effect changes with season
                        + Eid al-Fitr + Eid al-Adha (with sacrifice)
                        + Marhaba (normal years) + Marhaba 2021 (restricted)
                        + COVID-19 lockdown + drought restrictions
                        + memory: rho * last month's surprise   (the link with SARIMA)
        [v3] + rho12 * same month last year's surprise   (--seasonal-memory)
        [v3] driver blocks mixed over two months: w * this month + (1 - w) * last month,
             with w estimated from the data   (--lag-mix, replaces --billing-lag)

Every run also writes the KGA-Net + SARIMA average forecast and diagnostics (error by year,
by horizon, bias). Defaults reproduce KGA-Net v2 exactly; the v3 options are switched on by flags
or by menu choices 5 and 6.

Evaluation: rolling origin, 12 months ahead, one test year at a time (default 2020-2025),
against seasonal naive and SARIMA(1,0,1)(0,1,1)12. Never a random split.

Usage (in the folder that contains your files):
    python kga_net.py --data Tanger_Master_Dataset_Cleaned_2008_2025.txt

Useful options:
    --shocks FILE          event file (default: shock_features_monthly_2008_2025.csv, merged if found)
    --target COL           consumption column (default: water_consumption)
    --pop-column COL       pop_tanger_commune (default) or pop_prefecture
    --billing-lag 1        use calendar and event features shifted by one month
    --future-weather climatology   forecast with monthly weather averages instead of observed weather
    --test-years 2020 2021 2022 2023 2024 2025
    --seasonal-memory      v3: add last year's same-month surprise to the memory
    --lag-mix              v3: estimate the recording lag instead of fixing it at 0 or 1
    --diagnose FOLDER ...  only analyse forecasts.csv of existing result folders
    --out kga_results      output folder

Requires: numpy, pandas, scipy, statsmodels, matplotlib
    pip install numpy pandas scipy statsmodels matplotlib
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

TEMP_CANDIDATES = ["t2m_max", "weather_t2m_max", "t2m", "weather_t2m", "tmax_mean",
                   "temp_mean", "weather_temp_skin", "temp_skin"]
RAIN_CANDIDATES = ["weather_precip", "precip_total", "precip"]
EVENT_COLS = ["marhaba_normal", "marhaba_restricted_2021", "covid_lockdown",
              "drought_restriction_intensity"]
# Your project folder: the script looks here when the data are not next to it or in the current folder
DEFAULT_FOLDER = r"C:\Users\benkh\OneDrive\Desktop\Nouveau dossier\Doctorat\Tanger Water Demand Explainable ML"
DATA_NAMES = ("Tanger_Master_Dataset_Final.txt", "Tanger_Master_Dataset_Cleaned_2008_2025.txt")
SMOOTH_K = 3.0          # sharpness of the smooth hinge (per degree)
L2 = 1e-4               # light ridge penalty: keeps unseen events (e.g. COVID before 2020) at 0


# ============================================================================ data
def go_to_data_folder():
    """Work in the folder that holds the data: current folder, the script's folder, or DEFAULT_FOLDER."""
    here = os.path.dirname(os.path.abspath(__file__))
    for folder in (os.getcwd(), here, DEFAULT_FOLDER):
        if folder and os.path.isdir(folder) and any(os.path.exists(os.path.join(folder, n)) for n in DATA_NAMES):
            os.chdir(folder)
            return folder
    return None


def read_table(path):
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        head = f.readline()
    sep = "\t" if "\t" in head else (";" if ";" in head else ",")
    df = pd.read_csv(path, sep=sep)
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def to_float(s):
    if s.dtype == object:
        s = (s.astype(str).str.replace("\u00a0", "").str.replace(" ", "")
             .str.replace(",", ".").replace({"nan": np.nan, "": np.nan}))
    return pd.to_numeric(s, errors="coerce")


DROP_BLOCKS = {"heat": ["temp"], "rain": ["rain"], "ramadan": ["ramadan"],
               "eids": ["eid_fitr", "eid_adha"], "events": ["covid_lockdown", "drought_restriction_intensity"]}


def apply_drop(X, blocks, rep):
    """Ablation: a dropped component gets a constant input, so it adds nothing to the forecast."""
    for b in blocks or []:
        for key in DROP_BLOCKS[b]:
            X[key] = np.full_like(X[key], float(np.nanmean(X[key])) if key == "temp" else 0.0)
        rep.append(f"ABLATION: component '{b}' switched off")
    return X


def load_data(args, rep):
    df = read_table(args.data)
    if "date" not in df.columns:
        sys.exit("The data file needs a 'date' column (YYYY-MM).")
    df["date"] = pd.PeriodIndex(df["date"].astype(str).str[:7], freq="M").astype(str)

    missing_events = [c for c in EVENT_COLS if c not in df.columns]
    if missing_events and os.path.exists(args.shocks):
        sh = read_table(args.shocks)
        sh["date"] = sh["date"].astype(str).str[:7]
        df = df.merge(sh[["date"] + [c for c in EVENT_COLS if c in sh.columns]], on="date", how="left")
        rep.append(f"Event features merged from {args.shocks}")
    for c in df.columns:
        if c != "date":
            df[c] = to_float(df[c])

    if args.start:
        df = df[df["date"] >= args.start]
    if args.end:
        df = df[df["date"] <= args.end]
    if args.start or args.end:
        rep.append(f"Period restricted to {df['date'].iloc[0]} -> {df['date'].iloc[-1]} ({len(df)} months)")
    df = df.reset_index(drop=True)
    per = pd.PeriodIndex(df["date"], freq="M")
    df["month"] = per.month
    df["year"] = per.year
    if "n_days" not in df.columns:
        df["n_days"] = per.days_in_month

    if args.target not in df.columns:
        sys.exit(f"Target column '{args.target}' not found. Run merge_consumption.py first "
                 f"to add the volumes. Columns found: {list(df.columns)}")
    if args.pop_column not in df.columns:
        sys.exit(f"Population column '{args.pop_column}' not found.")

    temp_col = next((c for c in TEMP_CANDIDATES if c in df.columns), None)
    rain_col = next((c for c in RAIN_CANDIDATES if c in df.columns), None)
    if temp_col is None:
        sys.exit(f"No temperature column found (looked for {TEMP_CANDIDATES}).")
    rep.append(f"Target: {args.target} | population: {args.pop_column} | "
               f"temperature: {temp_col} | rain: {rain_col}")
    if "skin" in temp_col:
        rep.append("NOTE: skin temperature used. Replace it with air temperature (T2M_MAX) "
                   "when available: the script picks it up automatically.")

    # weather gaps -> monthly climatology
    for c in [temp_col, rain_col]:
        if c and df[c].isna().any():
            n = int(df[c].isna().sum())
            clim = df.groupby("month")[c].transform("mean")
            df[c] = df[c].fillna(clim)
            rep.append(f"{n} empty months in '{c}' filled with the average of the same calendar month")

    # weather follows the billing lag too: July heat shows up in August bills
    wcols = [c for c in (temp_col, rain_col) if c]
    if args.billing_lag:
        for c in wcols:
            df[c] = df[c].shift(1).bfill()
    if args.weather_window > 1:
        for c in wcols:
            df[c] = df[c].rolling(args.weather_window, min_periods=1).mean()
        rep.append(f"Weather averaged over {args.weather_window} months (bills covering several months)")

    # calendar + events, optionally shifted for billing lag
    cal = {"ramadan": "ramadan_share", "eid_fitr": "eid_fitr",
           "eid_adha": "eid_adha_sacrifice" if "eid_adha_sacrifice" in df.columns else "eid_adha"}
    feats = {}
    for k, c in cal.items():
        if c in df.columns:
            v = df[c].fillna(0)
            if args.billing_lag:
                v = df[c + "_lag1"].fillna(0) if c + "_lag1" in df.columns else v.shift(1).fillna(0)
            feats[k] = v.values
        else:
            feats[k] = np.zeros(len(df))
            rep.append(f"Calendar feature '{c}' not found -> block switched off")
    for c in EVENT_COLS:
        if c.startswith("marhaba") and not args.marhaba:
            feats[c] = np.zeros(len(df))
            continue
        if c in df.columns:
            v = df[c].fillna(0)
            feats[c] = (v.shift(1).fillna(0) if args.billing_lag else v).values
        else:
            feats[c] = np.zeros(len(df))
            rep.append(f"Event feature '{c}' not found -> block switched off")
    if not args.marhaba:
        rep.append("Operation Marhaba not in the model (transit via Tanger Med port; not separable from "
                   "the summer season). Use --marhaba to include it as a sensitivity test.")
    if args.billing_lag:
        rep.append("Recording lag ON: calendar, events AND weather shifted by one month "
                   "(consumption registered at the next meter reading)")

    shifts = {}
    for Yr in (args.anomaly_years or []):
        if (df["year"] == Yr).any():
            shifts[f"shift_{Yr}"] = (df["year"] == Yr).astype(float).values
    if shifts:
        rep.append("Level shifts for " + ", ".join(k[-4:] for k in shifts) +
                   ": unexplained changes in the recorded volumes, estimated separately (not demand effects)")

    ang = 2 * np.pi * (df["month"].values - 0.5) / 12
    X = {
        "logpop": np.log(df[args.pop_column].values),
        "sin1": np.sin(ang), "cos1": np.cos(ang), "sin2": np.sin(2 * ang), "cos2": np.cos(2 * ang),
        "sin3": np.sin(3 * ang), "cos3": np.cos(3 * ang),
        **{f"mon{m}": (df["month"].values == m).astype(float) for m in range(2, 13)},
        "temp": df[temp_col].values.astype(float),
        "rain": np.log1p(np.clip(df[rain_col].values, 0, None)) if rain_col else np.zeros(len(df)),
        **feats,
        **shifts,
    }
    vol = df[args.target].values.astype(float)
    # daily average (v2) or the monthly volume as recorded (--no-day-adjust: reading cycles do not
    # follow calendar days, so dividing by 28 or 31 days may create a false February-March jump)
    df["div_days"] = 1.0 if getattr(args, "no_day_adjust", False) else df["n_days"].astype(float)
    if getattr(args, "no_day_adjust", False):
        rep.append("Target = monthly recorded volume (not divided by the number of days)")
    y = np.log(vol / df["div_days"].values)
    return df, X, y, vol, temp_col


# ============================================================================ model
def softplus(x):
    return np.logaddexp(0.0, x)


def sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


def lag1(a):
    """Previous month's value (the first month repeats itself)."""
    out = np.empty_like(a)
    out[1:] = a[:-1]
    out[:1] = a[:1]
    return out


POS_EFFECTS = ("eid_adha", "marhaba", "marhaba_2021")   # knowledge: can only INCREASE demand
NEG_EFFECTS = ("drought",)                                # knowledge: can only DECREASE demand
# heat (only up) and rain (only down) are constrained inside their blocks

# parameters of the driver blocks: these are mixed between months when --lag-mix is on
DRIVER_PARAMS = ("tau1", "tau2", "tau3", "slope1", "slope2", "slope3", "rain", "ram0", "ram_sin",
                 "ram_cos", "eid_fitr", "eid_adha", "marhaba", "marhaba_2021", "covid", "drought")

SHIFT_KEYS = []          # level-shift dummies (set in main from --anomaly-years)
CONFIG = {"seasonal_memory": False, "lag_mix": False, "season": "fourier2"}   # v3 options (set in main)
SEED_OFFSET = 0          # --seed N shifts all random starts by 1000*N (0 = earlier runs exactly)
SEASON_SPECS = {   # parameter name -> column of X
    "fourier2": [("s1", "sin1"), ("c1", "cos1"), ("s2", "sin2"), ("c2", "cos2")],
    "fourier3": [("s1", "sin1"), ("c1", "cos1"), ("s2", "sin2"), ("c2", "cos2"), ("s3", "sin3"), ("c3", "cos3")],
    "monthly": [(f"m{m}", f"mon{m}") for m in range(2, 13)],          # January = reference month
}


def season_values(spec, th_get, months=np.arange(1, 13)):
    """Season effect (log scale) for calendar months 1..12."""
    ang = 2 * np.pi * (months - 0.5) / 12
    cols = {"sin1": np.sin(ang), "cos1": np.cos(ang), "sin2": np.sin(2 * ang), "cos2": np.cos(2 * ang),
            "sin3": np.sin(3 * ang), "cos3": np.cos(3 * ang),
            **{f"mon{m}": (months == m).astype(float) for m in range(2, 13)}}
    return sum(th_get(p) * cols[k] for p, k in SEASON_SPECS[spec])


class KGANet:
    NAMES = (["base", "elasticity"]
             + ["tau1", "tau2", "tau3", "slope1", "slope2", "slope3"]
             + ["rain", "ram0", "ram_sin", "ram_cos", "eid_fitr", "eid_adha"]
             + ["marhaba", "marhaba_2021", "covid", "drought", "rho"])

    def __init__(self, shift_keys=None, seasonal_memory=None, lag_mix=None, season=None):
        self.shift_keys = list(SHIFT_KEYS if shift_keys is None else shift_keys)
        self.seasonal = CONFIG["seasonal_memory"] if seasonal_memory is None else seasonal_memory
        self.mix = CONFIG["lag_mix"] if lag_mix is None else lag_mix
        self.season = CONFIG["season"] if season is None else season
        self.season_spec = SEASON_SPECS[self.season]
        extra = (["rho12"] if self.seasonal else []) + (["mix"] if self.mix else [])
        base = list(type(self).NAMES)
        # season parameters sit right after base and elasticity (v2 order: base, elasticity, s1, c1, s2, c2, ...)
        self.NAMES = base[:2] + [p for p, _ in self.season_spec] + base[2:] + extra + self.shift_keys
        self.ix = {n: i for i, n in enumerate(self.NAMES)}
        self.theta = None

    def p(self, th, name):
        return th[self.ix[name]]

    def eff(self, th, name):
        """Effect on log demand, with the knowledge-based direction constraints."""
        v = self.p(th, name)
        if name in POS_EFFECTS:
            return softplus(v)
        if name in NEG_EFFECTS:
            return -softplus(v)
        return v

    def heat(self, th, T):
        h = np.zeros_like(T, dtype=float)
        for k in (1, 2, 3):
            h += softplus(self.p(th, f"slope{k}")) * softplus(SMOOTH_K * (T - self.p(th, f"tau{k}"))) / SMOOTH_K
        return h

    # ---------------------------------------------------------------- structure
    def parts(self, th, X):
        """(trend + season + level shifts, driver blocks in the month of use)."""
        g = lambda n: X[n]
        e = lambda n: self.eff(th, n)
        base = self.p(th, "base") + self.p(th, "elasticity") * (g("logpop") - self.logpop_ref)
        for pn, key in self.season_spec:
            base = base + self.p(th, pn) * g(key)
        for k in self.shift_keys:                       # unexplained recording changes (not demand)
            base = base + self.p(th, k) * g(k)
        drv = self.heat(th, g("temp")) - softplus(self.p(th, "rain")) * g("rain")
        drv = drv + g("ramadan") * (self.p(th, "ram0") + self.p(th, "ram_sin") * g("sin1")
                                    + self.p(th, "ram_cos") * g("cos1"))
        drv = drv + e("eid_fitr") * g("eid_fitr") + e("eid_adha") * g("eid_adha")
        drv = drv + e("marhaba") * g("marhaba_normal") + e("marhaba_2021") * g("marhaba_restricted_2021")
        drv = drv + e("covid") * g("covid_lockdown") + e("drought") * g("drought_restriction_intensity")
        return base, drv

    def mix_w(self, th):
        """Share of a month's recorded volume that was used in that same month (lag-mix only)."""
        return sigmoid(self.p(th, "mix")) if self.mix else np.nan

    def structural(self, th, X, sl=slice(None)):
        if self.mix:
            base, drv = self.parts(th, X)
            w = self.mix_w(th)
            drv = w * drv + (1 - w) * lag1(drv)         # recorded = w * this month + (1 - w) * last month
            return (base + drv)[sl]
        # v2 path: same terms, added in exactly the v2 order so that v2 results reproduce to the digit
        g = lambda n: X[n]
        e = lambda n: self.eff(th, n)
        s = self.p(th, "base") + self.p(th, "elasticity") * (g("logpop") - self.logpop_ref)
        for pn, key in self.season_spec:                 # same left-to-right order as v2
            s = s + self.p(th, pn) * g(key)
        s = s + self.heat(th, g("temp")) - softplus(self.p(th, "rain")) * g("rain")
        s = s + g("ramadan") * (self.p(th, "ram0") + self.p(th, "ram_sin") * g("sin1")
                                + self.p(th, "ram_cos") * g("cos1"))
        s = s + e("eid_fitr") * g("eid_fitr") + e("eid_adha") * g("eid_adha")
        s = s + e("marhaba") * g("marhaba_normal") + e("marhaba_2021") * g("marhaba_restricted_2021")
        s = s + e("covid") * g("covid_lockdown") + e("drought") * g("drought_restriction_intensity")
        for k in self.shift_keys:
            s = s + self.p(th, k) * g(k)
        return s[sl]

    def rho(self, th):
        return np.tanh(self.p(th, "rho"))

    def rho12(self, th):
        return np.tanh(self.p(th, "rho12")) if self.seasonal else 0.0

    def pairs(self, idx):
        """Months whose previous month (and, with seasonal memory, same month last year) are in idx."""
        idx = np.asarray(idx)
        inset = np.zeros(idx.max() + 1, bool)
        inset[idx] = True
        cur = idx[idx >= (12 if self.seasonal else 1)]
        keep = inset[cur - 1]
        if self.seasonal:
            keep &= inset[cur - 12]
        cur = cur[keep]
        return cur, cur - 1, (cur - 12 if self.seasonal else None)

    def one_step_errors(self, th, X, y, idx):
        """One-month-ahead errors (only where the needed past months are in idx)."""
        s = self.structural(th, X)
        u = y - s
        cur, p1, p12 = self.pairs(idx)
        pred = s[cur] + self.rho(th) * u[p1]
        if self.seasonal:
            pred = pred + self.rho12(th) * u[p12]
        return y[cur] - pred

    def loss(self, th, X, y, idx):
        return self.loss_grad(th, X, y, idx)[0]

    def design(self, th, X):
        """Matrix of derivatives d(structural)/d(parameter), one column per parameter."""
        n = len(X["temp"])
        D = np.zeros((n, len(self.NAMES)))
        sig = sigmoid
        def c(name, col):
            D[:, self.ix[name]] = col
        c("base", np.ones(n))
        c("elasticity", X["logpop"] - self.logpop_ref)
        for nm, key in self.season_spec:
            c(nm, X[key])
        T = X["temp"]
        for k in (1, 2, 3):
            z = SMOOTH_K * (T - self.p(th, f"tau{k}"))
            c(f"tau{k}", -softplus(self.p(th, f"slope{k}")) * sig(z))
            c(f"slope{k}", sig(self.p(th, f"slope{k}")) * softplus(z) / SMOOTH_K)
        c("rain", -sig(self.p(th, "rain")) * X["rain"])
        R = X["ramadan"]
        c("ram0", R); c("ram_sin", R * X["sin1"]); c("ram_cos", R * X["cos1"])
        feat = {"eid_fitr": "eid_fitr", "eid_adha": "eid_adha", "marhaba": "marhaba_normal",
                "marhaba_2021": "marhaba_restricted_2021", "covid": "covid_lockdown",
                "drought": "drought_restriction_intensity"}
        for nm, key in feat.items():
            g = sig(self.p(th, nm))
            mult = g if nm in POS_EFFECTS else (-g if nm in NEG_EFFECTS else 1.0)
            c(nm, mult * X[key])
        for k in self.shift_keys:
            c(k, X[k])
        if self.mix:
            w = self.mix_w(th)
            for nm in DRIVER_PARAMS:
                j = self.ix[nm]
                D[:, j] = w * D[:, j] + (1 - w) * lag1(D[:, j])
            _, drv = self.parts(th, X)
            c("mix", (drv - lag1(drv)) * w * (1 - w))
        return D

    def loss_grad(self, th, X, y, idx):
        """Loss and its exact gradient (much faster than numerical gradients)."""
        s = self.structural(th, X)
        D = self.design(th, X)
        u = y - s
        rho = self.rho(th)
        cur, p1, p12 = self.pairs(idx)
        pred = s[cur] + rho * u[p1]
        dE = -D[cur] + rho * D[p1]
        if self.seasonal:
            r12 = self.rho12(th)
            pred = pred + r12 * u[p12]
            dE = dE + r12 * D[p12]
        e = y[cur] - pred
        fp = e / np.sqrt(e ** 2 + 1e-6)
        m = len(e)
        data = np.mean(np.sqrt(e ** 2 + 1e-6) - 1e-3)          # smooth absolute error (median)
        grad = fp @ dE / m
        grad[self.ix["rho"]] = np.mean(fp * (-(1 - rho ** 2) * u[p1]))
        if self.seasonal:
            grad[self.ix["rho12"]] = np.mean(fp * (-(1 - r12 ** 2) * u[p12]))
        skip = ("base", "elasticity", "tau1", "tau2", "tau3", "rho", "rain", "slope1", "slope2", "slope3",
                "rho12", "mix")
        pen = 0.0
        for nm in self.NAMES:
            if nm in skip:
                continue
            v = self.p(th, nm)
            if nm in POS_EFFECTS + NEG_EFFECTS:
                pen += softplus(v) ** 2
                grad[self.ix[nm]] += L2 * 2 * softplus(v) * sigmoid(v)
            else:
                pen += v ** 2
                grad[self.ix[nm]] += L2 * 2 * v
        for k in (1, 2, 3):
            v = self.p(th, f"slope{k}")
            pen += softplus(v) ** 2
            grad[self.ix[f"slope{k}"]] += L2 * 2 * softplus(v) * sigmoid(v)
        return data + L2 * pen, grad

    def fit(self, X, y, idx, starts=6, seed=0):
        idx = np.asarray(idx)
        rng = np.random.default_rng(seed)
        self.logpop_ref = float(np.mean(X["logpop"][idx]))
        T = X["temp"][idx]
        q = np.quantile(T, [0.05, 0.5, 0.7, 0.85, 0.95])
        bounds = [(None, None)] * len(self.NAMES)
        for k in (1, 2, 3):
            bounds[self.ix[f"tau{k}"]] = (q[0], q[4])
        bounds[self.ix["rho"]] = (-3, 3)
        if self.seasonal:
            bounds[self.ix["rho12"]] = (-3, 3)
        if self.mix:
            bounds[self.ix["mix"]] = (-6, 6)
        best = None
        for st in range(starts):
            th = rng.normal(0, 0.01, len(self.NAMES))
            th[self.ix["base"]] = np.mean(y[idx])
            th[self.ix["elasticity"]] = 1.0
            for k, qq in zip((1, 2, 3), q[1:4]):
                th[self.ix[f"tau{k}"]] = qq + rng.normal(0, 0.5 if st else 0)
                th[self.ix[f"slope{k}"]] = -3.0
            th[self.ix["rain"]] = -4.0
            for n in POS_EFFECTS + NEG_EFFECTS:
                th[self.ix[n]] = -4.0
            th[self.ix["rho"]] = 0.5
            if self.seasonal:
                th[self.ix["rho12"]] = 0.3
            if self.mix:
                th[self.ix["mix"]] = rng.normal(0, 1.0) if st else 0.0
            r = minimize(self.loss_grad, th, args=(X, y, idx), jac=True, method="L-BFGS-B",
                         bounds=bounds, options={"maxiter": 3000, "maxfun": 20000})
            if best is None or r.fun < best.fun:
                best = r
        self.theta = best.x
        e = self.one_step_errors(self.theta, X, y, idx)
        self.err_q = np.quantile(e, [0.1, 0.9])
        s = self.structural(self.theta, X)
        self.t_last = idx[-1]
        self.u_hist = np.full(len(y), np.nan)          # surprises of the training months
        self.u_hist[idx] = y[idx] - s[idx]
        self.last_u = self.u_hist[self.t_last]
        self.fit_loss = best.fun
        return self

    def forecast(self, X, origin, horizon_idx, cal_q=None):
        """horizon_idx: indices to forecast after the last training month.
        cal_q: out-of-sample error quantiles (10%, 90%) from calibrate().
        Memory: u(t) = rho * u(t-1) [+ rho12 * u(t-12)], run forward from the last training month."""
        th = self.theta
        s = self.structural(th, X)
        rho, r12 = self.rho(th), self.rho12(th)
        horizon_idx = np.asarray(horizon_idx)
        u = self.u_hist.copy()
        if horizon_idx.max() >= len(u):
            u = np.concatenate([u, np.full(horizon_idx.max() + 1 - len(u), np.nan)])
        for j in range(self.t_last + 1, int(horizon_idx.max()) + 1):
            prev = u[j - 1] if np.isfinite(u[j - 1]) else 0.0
            nxt = rho * prev
            if self.seasonal and j - 12 >= 0 and np.isfinite(u[j - 12]):
                nxt += r12 * u[j - 12]
            u[j] = nxt
        out = []
        for j in horizon_idx:
            h = j - self.t_last
            mid = s[j] + u[j]
            if cal_q is not None:
                out.append((mid, mid + cal_q[0], mid + cal_q[1]))
            else:
                scale = np.sqrt(sum(rho ** (2 * i) for i in range(h)))
                out.append((mid, mid + self.err_q[0] * scale, mid + self.err_q[1] * scale))
        return np.array(out)

    def effects(self, X, idx, months_df):
        """Interpretable effects (in %, except elasticity and memory)."""
        th = self.theta
        pct = lambda v: 100 * (np.exp(v) - 1)
        T = X["temp"][idx]
        t50, t90 = np.quantile(T, [0.5, 0.9])
        ram_months = sorted(set(months_df[idx][X["ramadan"][idx] > 0]))
        ang = 2 * np.pi * (np.array(ram_months) - 0.5) / 12
        ram = (self.p(th, "ram0") + self.p(th, "ram_sin") * np.sin(ang) + self.p(th, "ram_cos") * np.cos(ang))
        return {
            "elasticity": self.p(th, "elasticity"),
            "heat": pct(self.heat(th, np.array([t90]))[0] - self.heat(th, np.array([t50]))[0]),
            "rain": pct(-softplus(self.p(th, "rain")) * np.log1p(50)),
            "ramadan": float(np.mean(pct(ram))) if len(ram_months) else np.nan,
            "eid_fitr": pct(self.eff(th, "eid_fitr")),
            "eid_adha": pct(self.eff(th, "eid_adha")),
            "marhaba": pct(self.eff(th, "marhaba")),
            "marhaba_2021": pct(self.eff(th, "marhaba_2021")),
            "covid": pct(self.eff(th, "covid")),
            "drought": pct(self.eff(th, "drought") * 3 / 7),
            "rho": self.rho(th),
            "rho12": self.rho12(th) if self.seasonal else np.nan,
            "mix_w": self.mix_w(th),
        }


EFFECT_LABELS = {
    "elasticity": ("Population elasticity (1% more people -> x% more water)", "x", None),
    "heat": ("Heat: from median to 90th-percentile temperature", "%", "temp"),
    "rain": ("Rain, 50 mm in the month", "%", "rain"),
    "ramadan": ("Ramadan, full month (average over the months where it fell)", "%", "ramadan"),
    "eid_fitr": ("Eid al-Fitr month", "%", "eid_fitr"),
    "eid_adha": ("Eid al-Adha month (with sacrifice)  [can only increase]", "%", "eid_adha"),
    "marhaba": ("Marhaba, full month, normal years  [can only increase]", "%", "marhaba_normal"),
    "marhaba_2021": ("Marhaba 2021, no Spanish ports  [can only increase]", "%", "marhaba_restricted_2021"),
    "covid": ("COVID-19 strict lockdown, full month", "%", "covid_lockdown"),
    "drought": ("Drought restrictions, Mon-Wed closures  [can only decrease]", "%", "drought_restriction_intensity"),
    "rho": ("Memory (share of last month's surprise carried over)", "x", None),
}
EXTRA_LABELS = {
    "rho12": ("Seasonal memory (share of last year's surprise, same month)", "x", None),
    "mix_w": ("Recording mix: share of a month's use recorded in that same month", "x", None),
}


def detect_billing_spikes(y, X, threshold=1.5):
    """Months far from the same month in the 2 years before and after (x1.5 or /1.5),
    except months with a known event (COVID lockdown, drought restrictions)."""
    s = pd.Series(np.exp(y))
    neigh = pd.concat([s.shift(k) for k in (24, 12, -12, -24)], axis=1).median(axis=1)
    ratio = s / neigh
    event = (X["covid_lockdown"] > 0) | (X["drought_restriction_intensity"] > 0)
    for k in X:
        if k.startswith("shift_"):
            event = event | (X[k] > 0)
    flag = ((ratio > threshold) | (ratio < 1 / threshold)) & ~pd.Series(event) & s.notna()
    return flag.values, ratio.values, np.log(neigh.values)


def calibrate(X, y, train, seed=0, backs=(36, 24, 12), extra_backs=(48, 60, 72, 84)):
    """Out-of-sample 12-month errors from earlier origins inside the training data.
    Their 10% and 90% quantiles give honest 80% forecast intervals.
    v3 fix: a window whose test year is a level-shift year never seen in its training part is skipped
    (its shift cannot be estimated there, which biased the intervals); older windows replace it."""
    errs, used = [], 0
    for back in tuple(backs) + tuple(extra_backs):
        if used >= len(backs):
            break
        if len(train) - back < 84:
            continue
        tr = train[:len(train) - back]
        te = train[len(train) - back:len(train) - back + 12]
        if any(X[k][te].any() and not X[k][tr].any() for k in SHIFT_KEYS):
            continue
        used += 1
        m = KGANet().fit(X, y, tr, starts=3, seed=seed + back)
        f = m.forecast(X, tr[-1], te)
        errs.extend(y[te] - f[:, 0])
    return np.quantile(errs, [0.1, 0.9]) if len(errs) >= 12 else None


# ============================================================================ diagnostics
def diagnose(fcs, out_dir=None, label=""):
    """Where does each model lose accuracy? Error by year, by forecast horizon and bias.
    Every test year starts in January, so the horizon h equals the calendar month."""
    models = [(c, n) for c, n in (("kga_net", "KGA-Net"), ("sarima", "SARIMA"),
                                  ("kga_sarima_avg", "KGA-Net + SARIMA"),
                                  ("seasonal_naive", "Seasonal naive")) if c in fcs.columns]
    f = fcs.copy()
    per = pd.PeriodIndex(f["date"], freq="M")
    f["year"], f["h"] = per.year, per.month
    lines = [f"DIAGNOSTICS {label}".strip(),
             "Every forecast starts in January, so horizon h = calendar month (they cannot be separated).",
             "Bias = mean of (forecast - actual) / actual: negative = the model under-forecasts.", ""]
    tabs = {}
    for key, grp in (("year", "year"), ("horizon", "h")):
        rows = []
        for g, d in f.groupby(grp):
            row = {grp: g}
            for c, n in models:
                ok = d[c].notna()
                pe = 100 * (d.loc[ok, c] - d.loc[ok, "actual"]) / d.loc[ok, "actual"]
                row[f"{n} MAPE %"] = round(float(pe.abs().mean()), 2) if ok.any() else np.nan
                row[f"{n} bias %"] = round(float(pe.mean()), 2) if ok.any() else np.nan
            rows.append(row)
        tabs[key] = pd.DataFrame(rows)
        lines += [f"By {'year' if key == 'year' else 'horizon h (= calendar month)'}:",
                  tabs[key].to_string(index=False), ""]
    if "kga_net" in f and "sarima" in f:
        gap = lambda d: (100 * (d["kga_net"] - d["actual"]).abs() / d["actual"]).mean() - \
                        (100 * (d["sarima"] - d["actual"]).abs() / d["actual"]).mean()
        lines.append(f"MAPE gap KGA-Net minus SARIMA: all test months {gap(f):+.2f} points")
        for Y in sorted(f["year"].unique()):
            lines.append(f"  without {Y}: {gap(f[f['year'] != Y]):+.2f} points")
        early, late = f[f["h"] <= 3], f[f["h"] >= 10]
        lines.append(f"  horizons 1-3: {gap(early):+.2f} | horizons 10-12: {gap(late):+.2f}")
        lines.append("")
    if out_dir:
        tabs["year"].to_csv(os.path.join(out_dir, "diagnostics_by_year.csv"), index=False)
        tabs["horizon"].to_csv(os.path.join(out_dir, "diagnostics_by_horizon.csv"), index=False)
        with open(os.path.join(out_dir, "diagnostics.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    return lines


# ============================================================================ baselines
def seasonal_naive(y, idx_test, skip=None):
    """Same month one year earlier; if that year is a level-shift year, the last normal year."""
    out = []
    for j in idx_test:
        k = j - 12
        while skip is not None and k >= 12 and skip[k]:
            k -= 12
        out.append(y[k])
    return np.array(out)


def sarima_forecast(y_train, steps, exog_train=None, exog_future=None):
    """SARIMA(1,0,1)(0,1,1)12; level-shift years enter as inputs, so it gets the same
    information as KGA-Net."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    mod = SARIMAX(y_train, exog=exog_train, order=(1, 0, 1), seasonal_order=(0, 1, 1, 12),
                  enforce_stationarity=False, enforce_invertibility=False)
    res = mod.fit(disp=False)
    fc = res.get_forecast(steps=int(steps), exog=exog_future)
    ci = np.asarray(fc.conf_int(alpha=0.2))
    return np.asarray(fc.predicted_mean), ci[:, 0], ci[:, 1]


def dm_test(e1, e2, h=12):
    """Diebold-Mariano test on absolute errors, with the Harvey-Leybourne-Newbold correction.
    Negative statistic: model 1 has smaller errors. Returns (statistic, p-value)."""
    from scipy import stats
    d = np.abs(e1) - np.abs(e2)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 12:
        return np.nan, np.nan
    dbar = d.mean()
    acov = lambda k: np.sum((d[k:] - dbar) * (d[:n - k] - dbar)) / n
    var = acov(0) + 2 * sum((1 - k / h) * acov(k) for k in range(1, h))
    if var <= 0:
        var = acov(0)
    dm = dbar / np.sqrt(var / n)
    dm *= np.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-9))
    return dm, 2 * (1 - stats.t.cdf(abs(dm), df=n - 1))


def metrics(actual, pred, lo=None, hi=None, scale=1.0):
    err = pred - actual
    m = {"MAE": np.mean(np.abs(err)), "RMSE": np.sqrt(np.mean(err ** 2)),
         "MAPE_%": 100 * np.mean(np.abs(err) / actual), "MASE": np.mean(np.abs(err)) / scale}
    if lo is not None:
        m["coverage80_%"] = 100 * np.mean((actual >= lo) & (actual <= hi))
    return m


# ============================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=None,
                    help="default: Tanger_Master_Dataset_Final.txt, else Tanger_Master_Dataset_Cleaned_2008_2025.txt")
    ap.add_argument("--shocks", default="shock_features_monthly_2008_2025.csv")
    ap.add_argument("--target", default="water_consumption")
    ap.add_argument("--pop-column", default="pop_tanger_commune")
    ap.add_argument("--billing-lag", type=int, default=0, choices=[0, 1])
    ap.add_argument("--future-weather", default="observed", choices=["observed", "climatology"])
    ap.add_argument("--test-years", type=int, nargs="+", default=[2020, 2021, 2022, 2023, 2024, 2025])
    ap.add_argument("--start", default=None, help="first month used, e.g. 2008-01")
    ap.add_argument("--end", default=None, help="last month used, e.g. 2020-12")
    ap.add_argument("--no-spike-cleaning", action="store_true",
                    help="keep abnormal billing months as they are")
    ap.add_argument("--no-stability", action="store_true", help="skip the leave-one-year-out check")
    ap.add_argument("--drop", nargs="*", default=[], choices=list(DROP_BLOCKS),
                    help="ablation: switch off one or more components (heat rain ramadan eids events)")
    ap.add_argument("--marhaba", action="store_true",
                    help="include Operation Marhaba (removed by default: transit through Tanger Med, "
                         "and not separable from the summer season)")
    ap.add_argument("--anomaly-years", type=int, nargs="*", default=[],
                    help="years with an unexplained level change in the data (e.g. 2021 2022 2023)")
    ap.add_argument("--weather-window", type=int, default=1, choices=[1, 2, 3],
                    help="average the weather over this many months (bills covering 2 months -> 2)")
    ap.add_argument("--seed", type=int, default=0,
                    help="change the random starting points (robustness check); 0 = default")
    ap.add_argument("--season", default="fourier2", choices=list(SEASON_SPECS),
                    help="seasonal shape: fourier2 (v2), fourier3, or monthly (one value per calendar month)")
    ap.add_argument("--no-day-adjust", action="store_true",
                    help="model the recorded monthly volume instead of the daily average")
    ap.add_argument("--seasonal-memory", action="store_true",
                    help="v3: also carry last year's surprise for the same month (like SARIMA's seasonal part)")
    ap.add_argument("--lag-mix", action="store_true",
                    help="v3: estimate the share of a month's use recorded in that same month, instead of "
                         "choosing --billing-lag 0 or 1 (switches --billing-lag off)")
    ap.add_argument("--diagnose", nargs="+", default=None, metavar="FOLDER",
                    help="only print error diagnostics from forecasts.csv in existing result folders")
    ap.add_argument("--out", default="kga_results")
    args = ap.parse_args(argv)
    if args.data is None or not os.path.exists(args.data):
        go_to_data_folder()
    if args.diagnose:
        for fold in args.diagnose:
            path = os.path.join(fold, "forecasts.csv")
            if not os.path.exists(path):
                print(f"No forecasts.csv in {fold}")
                continue
            print("\n".join(diagnose(pd.read_csv(path), fold, label=os.path.basename(os.path.abspath(fold)))))
        return None
    CONFIG["season"] = args.season
    global SEED_OFFSET
    SEED_OFFSET = 1000 * args.seed
    CONFIG["seasonal_memory"] = args.seasonal_memory
    CONFIG["lag_mix"] = args.lag_mix
    if args.lag_mix and args.billing_lag:
        args.billing_lag = 0
        print("Note: --lag-mix estimates the recording lag, so --billing-lag is switched off.")
    # Work in the script's own folder when the data file is not in the current folder
    # (e.g. when the script is launched from C:\Users\Otman or by double-click).
    here = os.path.dirname(os.path.abspath(__file__))
    if args.data is None:
        for cand in ("Tanger_Master_Dataset_Final.txt", "Tanger_Master_Dataset_Cleaned_2008_2025.txt"):
            if os.path.exists(cand) or os.path.exists(os.path.join(here, cand)):
                args.data = cand
                break
        else:
            args.data = "Tanger_Master_Dataset_Final.txt"
    if not os.path.exists(args.data) and os.path.exists(os.path.join(here, args.data)):
        os.chdir(here)
    if not os.path.exists(args.data):
        sys.exit(f"Data file not found: {args.data}\nPut it in {here} or give its full path with --data.")
    print(f"Folder: {os.getcwd()}\nData:   {args.data}")
    args.out = os.path.abspath(args.out)
    os.makedirs(args.out, exist_ok=True)

    rep = ["KGA-NET REPORT - monthly water demand, Tanger", ""]
    if args.season != "fourier2" or args.no_day_adjust:
        rep.append(f"Season: {args.season}" + (" | target not divided by days" if args.no_day_adjust else ""))
    if args.seasonal_memory or args.lag_mix:
        rep.append("KGA-Net v3 options: " + ", ".join(
            n for n, on in (("seasonal memory", args.seasonal_memory), ("estimated recording mix", args.lag_mix))
            if on))
    df, X, y, vol, temp_col = load_data(args, rep)
    X = apply_drop(X, args.drop, rep)
    global SHIFT_KEYS
    SHIFT_KEYS = [k for k in X if k.startswith("shift_")]
    ok = np.isfinite(y)
    rep.append(f"Months with consumption: {ok.sum()} ({df.loc[ok, 'date'].iloc[0]} -> {df.loc[ok, 'date'].iloc[-1]})")

    lpcd = vol * 1000 / (df[args.pop_column].values * df["n_days"].values)
    rep.append(f"Litres per person per day: median {np.nanmedian(lpcd):.0f}, "
               f"min {np.nanmin(lpcd):.0f}, max {np.nanmax(lpcd):.0f}")
    yl = pd.Series(lpcd).groupby(df["year"].values).mean()
    roll = yl.rolling(5, center=True, min_periods=3).median()
    odd_years = [int(Yy) for Yy in yl.index if abs(yl[Yy] / roll[Yy] - 1) > 0.20]
    if odd_years:
        rep.append("Years far (>20%) from their neighbours in per-capita use: "
                   + ", ".join(f"{Yy} ({yl[Yy]:.0f})" for Yy in odd_years)
                   + " -> recording change? see --anomaly-years")
    if np.nanmedian(lpcd) > 300:
        rep.append("Note: per-capita use is high for a city (usual 100-250 L/day); plausible only if "
                   "the volume includes industry, port and tourism.")
    rep.append("")

    # ------------------------------------------------------------ abnormal billing months
    flagged = np.zeros(len(y), dtype=bool)
    y_raw = y.copy()
    if not args.no_spike_cleaning:
        flagged, ratio, log_neigh = detect_billing_spikes(y, X)
        if flagged.any():
            y = y.copy()
            y[flagged] = log_neigh[flagged]          # replaced by the usual level of that month
            rep.append(f"ABNORMAL MONTHS (recording anomalies) replaced by the usual level of the same month "
                       f"(the same cleaned history is given to ALL models): {flagged.sum()}")
            for j in np.where(flagged)[0]:
                rep.append(f"  {df['date'].iloc[j]}: {ratio[j]:.2f} x the usual level")
            rep.append("  Known events (COVID, drought) and level-shift years are never treated as abnormal. "
                       "Use --no-spike-cleaning to switch this off.")
            rep.append("")

    # ------------------------------------------------------------ rolling evaluation
    rows, rows_reg, fc_rows = [], [], []
    for Y in args.test_years:
        train = np.where(ok & (df["year"].values < Y))[0]
        test = np.where(ok & (df["year"].values == Y))[0]
        if len(train) < 96 or len(test) == 0:
            continue
        train = np.arange(train[0], train[-1] + 1)          # contiguous history
        if not np.all(ok[train]):
            train = train[ok[train]]
        origin = train[-1]
        Xf = X
        if args.future_weather == "climatology":
            Xf = {k: v.copy() for k, v in X.items()}
            for key in ("temp", "rain"):
                clim = pd.Series(X[key][train]).groupby(df["month"].values[train]).mean()
                Xf[key][test] = clim.reindex(df["month"].values[test]).values
        scale = np.mean(np.abs(vol[train][12:] - vol[train][:-12]))
        actual = vol[test]                     # always compared with the REAL volumes
        nd = df["div_days"].values[test]
        reg = ~flagged[test]

        model = KGANet().fit(X, y, train, seed=Y + SEED_OFFSET)
        cal_q = calibrate(X, y, train, seed=Y + SEED_OFFSET)
        f = model.forecast(Xf, origin, test, cal_q)
        kga = np.exp(f[:, 0]) * nd
        kga_lo, kga_hi = np.exp(f[:, 1]) * nd, np.exp(f[:, 2]) * nd
        rows.append({"year": Y, "model": "KGA-Net", **metrics(actual, kga, kga_lo, kga_hi, scale)})
        shift_mask = np.zeros(len(y), bool)
        for sk in SHIFT_KEYS:
            shift_mask |= X[sk] > 0
        sn = np.exp(seasonal_naive(y, test, shift_mask)) * nd
        rows.append({"year": Y, "model": "Seasonal naive", **metrics(actual, sn, scale=scale)})
        if reg.any():
            rows_reg.append({"year": Y, "model": "KGA-Net",
                             **metrics(actual[reg], kga[reg], kga_lo[reg], kga_hi[reg], scale)})
            rows_reg.append({"year": Y, "model": "Seasonal naive", **metrics(actual[reg], sn[reg], scale=scale)})
        try:
            ex_cols = [sk for sk in SHIFT_KEYS if X[sk][train].any()]
            ex_tr = np.column_stack([X[sk][train] for sk in ex_cols]) if ex_cols else None
            fut = np.arange(origin + 1, test[-1] + 1)
            ex_fu = np.column_stack([X[sk][fut] for sk in ex_cols]) if ex_cols else None
            m_s, lo_s, hi_s = sarima_forecast(y[train], int(test[-1] - origin), ex_tr, ex_fu)
            sel = test - origin - 1
            sar = np.exp(m_s[sel]) * nd
            sar_lo, sar_hi = np.exp(lo_s[sel]) * nd, np.exp(hi_s[sel]) * nd
            rows.append({"year": Y, "model": "SARIMA", **metrics(actual, sar, sar_lo, sar_hi, scale)})
            if reg.any():
                rows_reg.append({"year": Y, "model": "SARIMA",
                                 **metrics(actual[reg], sar[reg], sar_lo[reg], sar_hi[reg], scale)})
        except Exception as e:
            sar = np.full(len(test), np.nan)
            rep.append(f"SARIMA failed for {Y}: {e}")
        # combination: simple average of the KGA-Net and SARIMA forecasts (Bates & Granger 1969)
        comb = 0.5 * (kga + sar)
        if np.all(np.isfinite(comb)):
            rows.append({"year": Y, "model": "KGA-Net + SARIMA", **metrics(actual, comb, scale=scale)})
            if reg.any():
                rows_reg.append({"year": Y, "model": "KGA-Net + SARIMA",
                                 **metrics(actual[reg], comb[reg], scale=scale)})
        for k, j in enumerate(test):
            fc_rows.append({"date": df["date"].iloc[j], "actual": actual[k], "kga_net": kga[k],
                            "kga_lo80": np.exp(f[k, 1]) * nd[k], "kga_hi80": np.exp(f[k, 2]) * nd[k],
                            "seasonal_naive": sn[k], "sarima": sar[k], "kga_sarima_avg": comb[k],
                            "abnormal_billing": int(flagged[j])})
        print(f"  test year {Y} done")

    res = pd.DataFrame(rows)
    fcs = pd.DataFrame(fc_rows)
    os.makedirs(args.out, exist_ok=True)      # recreate if it was deleted or moved during the run
    res.round(3).to_csv(os.path.join(args.out, "metrics_by_year.csv"), index=False)
    fcs.round(1).to_csv(os.path.join(args.out, "forecasts.csv"), index=False)
    overall = res.groupby("model").mean(numeric_only=True).drop(columns="year").round(3)
    overall = overall.sort_values("MASE")
    overall.to_csv(os.path.join(args.out, "metrics_overall.csv"))
    rep.append("ROLLING EVALUATION (12 months ahead, one test year at a time, averaged)")
    rep.append(overall.to_string())
    rep.append("MASE < 1 means better than the seasonal naive error measured on the training data.")
    if rows_reg and flagged.any():
        res_reg = pd.DataFrame(rows_reg)
        ov_reg = res_reg.groupby("model").mean(numeric_only=True).drop(columns="year").round(3).sort_values("MASE")
        ov_reg.to_csv(os.path.join(args.out, "metrics_overall_regular_months.csv"))
        rep.append("")
        rep.append("Same evaluation on REGULAR months only (abnormal months excluded from the score):")
        rep.append(ov_reg.to_string())
    if len(fcs):
        rep.append("")
        rep.append("DIEBOLD-MARIANO TEST (are the error differences significant? absolute errors, 12-month horizon)")
        dm_rows = []
        for sub, mask in (("all months", np.ones(len(fcs), bool)),
                          ("regular months", fcs["abnormal_billing"].values == 0)):
            f_ = fcs[mask]
            e = {m_: (f_["actual"] - f_[c_]).values for m_, c_ in
                 (("KGA-Net", "kga_net"), ("SARIMA", "sarima"), ("Seasonal naive", "seasonal_naive"),
                  ("KGA-Net + SARIMA", "kga_sarima_avg"))}
            for a_, b_ in (("KGA-Net", "SARIMA"), ("KGA-Net", "Seasonal naive"), ("SARIMA", "Seasonal naive"),
                           ("KGA-Net + SARIMA", "SARIMA"), ("KGA-Net + SARIMA", "KGA-Net")):
                st, pv = dm_test(e[a_], e[b_])
                if not np.isfinite(st):
                    continue
                better = a_ if st < 0 else b_
                verdict = (f"{better} significantly better" if pv < 0.05 else
                           f"{better} better, weak evidence" if pv < 0.10 else "no significant difference")
                dm_rows.append({"months": sub, "comparison": f"{a_} vs {b_}", "DM": round(st, 2),
                                "p_value": round(pv, 3), "verdict": verdict})
        if dm_rows:
            dmt = pd.DataFrame(dm_rows)
            dmt.to_csv(os.path.join(args.out, "diebold_mariano.csv"), index=False)
            rep.append(dmt.to_string(index=False))
    if args.future_weather == "observed":
        rep.append("Note: forecasts use the OBSERVED weather of the test year (driver analysis setting). "
                   "Run with --future-weather climatology for a strict forecasting setting.")
    rep.append("")
    if len(fcs):
        rep += diagnose(fcs, args.out)

    # ------------------------------------------------------------ final fit on all data: effects
    all_idx = np.where(ok)[0]
    all_idx = np.arange(all_idx[0], all_idx[-1] + 1)
    all_idx = all_idx[ok[all_idx]]
    mon = df["month"].values
    final = KGANet().fit(X, y, all_idx, starts=8, seed=1 + SEED_OFFSET)
    th = final.theta
    p = lambda n: final.p(th, n)
    pct = lambda v: 100 * (np.exp(v) - 1)
    est = final.effects(X, all_idx, mon)

    labels = dict(EFFECT_LABELS)
    if args.seasonal_memory:
        labels["rho12"] = EXTRA_LABELS["rho12"]
    if args.lag_mix:
        labels["mix_w"] = EXTRA_LABELS["mix_w"]
    present = {}
    for k, (_, _, feat) in labels.items():
        present[k] = True if feat is None else bool(np.any(X[feat][all_idx] != 0))

    # separability: can the timing of each event be told apart from the normal season and the
    # other events? (R2 of the event explained by calendar-month dummies + other events)
    sep_r2 = {}
    month_dum = np.column_stack([(mon[all_idx] == mm).astype(float) for mm in range(1, 13)])
    feats_all = {k: X[f][all_idx] for k, (_, _, f) in labels.items() if f}
    for k, v in feats_all.items():
        if k in ("heat", "rain") or not present[k]:
            continue
        others = [feats_all[o] for o in feats_all if o not in (k, "heat", "rain") and present[o]]
        others += [X[sk][all_idx] for sk in SHIFT_KEYS]
        Z = np.column_stack([month_dum] + others) if others else month_dum
        coef, *_ = np.linalg.lstsq(Z, v, rcond=None)
        resid = v - Z @ coef
        sep_r2[k] = 1 - resid.var() / v.var() if v.var() > 0 else 1.0

    # leave-one-year-out (jackknife): refit without each year, see if each effect keeps its sign
    jack, jack_heat, jack_ram = [], [], []
    if not args.no_stability:
        years = [Yr for Yr in sorted(set(df["year"].values[all_idx]))
                 if (df["year"].values[all_idx] == Yr).sum() >= 10]
        print(f"  stability check: refitting {len(years)} times, leaving out one year each time...")
        Tgrid_j = np.linspace(np.nanmin(X["temp"][all_idx]), np.nanmax(X["temp"][all_idx]), 60)
        ang_j = 2 * np.pi * (np.arange(1, 13) - 0.5) / 12
        for Yr in years:
            sub = all_idx[df["year"].values[all_idx] != Yr]
            mj = KGANet().fit(X, y, sub, starts=3, seed=int(Yr) + SEED_OFFSET)
            jack.append(mj.effects(X, sub, mon))
            thj = mj.theta
            jack_heat.append(100 * (np.exp(mj.heat(thj, Tgrid_j) - mj.heat(thj, Tgrid_j[:1])) - 1))
            jack_ram.append(100 * (np.exp(mj.p(thj, "ram0") + mj.p(thj, "ram_sin") * np.sin(ang_j)
                                          + mj.p(thj, "ram_cos") * np.cos(ang_j)) - 1))
    rows_e = []
    for k, (label, unit, _) in labels.items():
        e0 = est[k]
        if not present[k] or not np.isfinite(e0):
            why = ("removed from the model" if k.startswith("marhaba") and not args.marhaba
                   else "not in the data")
            rows_e.append({"effect": label, "estimate": np.nan, "unit": unit, "low90": np.nan,
                           "high90": np.nan, "same_sign_%": np.nan, "verdict": why})
            continue
        if jack:
            vals = np.array([j_[k] for j_ in jack], dtype=float)
            n = len(vals)
            se = np.sqrt((n - 1) / n * np.sum((vals - vals.mean()) ** 2))
            ref = 1.0 if k == "elasticity" else 0.0
            same = 100 * np.mean(np.sign(vals - ref) == np.sign(e0 - ref))
            lo, hi = e0 - 1.645 * se, e0 + 1.645 * se
            constrained = k in POS_EFFECTS + NEG_EFFECTS + ("heat", "rain")
            if k in ("elasticity", "rho", "rho12", "mix_w"):
                verdict = "reliable" if se < 0.25 * max(abs(e0), 1e-9) else "uncertain"
            elif sep_r2.get(k, 0) > 0.9:
                verdict = f"not separable from the season/other events (R2={sep_r2[k]:.2f})"
            elif constrained and abs(e0) < 0.1:
                verdict = "~0: no evidence of an effect"
            elif constrained:
                # the sign is forced, so 'same sign' says nothing: the 90% range must exclude 0
                verdict = "reliable" if (lo > 0.1 or hi < -0.1) else "uncertain"
            elif same >= 90 and abs(e0) > 1.645 * se:
                verdict = "reliable"
            elif same >= 75:
                verdict = "uncertain"
            else:
                verdict = "unstable"
        else:
            lo = hi = same = np.nan
            verdict = "not checked"
        rows_e.append({"effect": label, "estimate": e0, "unit": unit, "low90": lo, "high90": hi,
                       "same_sign_%": same, "verdict": verdict})
    effects = pd.DataFrame(rows_e)
    os.makedirs(args.out, exist_ok=True)
    effects.round(3).to_csv(os.path.join(args.out, "effects.csv"), index=False)

    months = np.arange(1, 13)
    ang = 2 * np.pi * (months - 0.5) / 12
    ram_m = pct(p("ram0") + p("ram_sin") * np.sin(ang) + p("ram_cos") * np.cos(ang))
    season = season_values(final.season, p, months)
    season_pct = pct(season - season.mean())
    Tgrid = np.linspace(np.nanmin(X["temp"][all_idx]), np.nanmax(X["temp"][all_idx]), 60)
    heat_pct = pct(final.heat(th, Tgrid) - final.heat(th, Tgrid[:1]))
    # Ramadan: only calendar months where Ramadan actually fell in the data (no extrapolation)
    ram_seen = set(df["month"].values[all_idx][X["ramadan"][all_idx] > 0])
    ram_obs = np.array([m_ in ram_seen for m_ in months])
    ram_m = np.where(ram_obs, ram_m, np.nan)
    curves = pd.DataFrame({"month": months, "ramadan_full_month_%": np.round(ram_m, 2),
                           "ramadan_observed": ram_obs, "season_%": season_pct.round(2)})
    heat_tab = pd.DataFrame({temp_col: Tgrid.round(2), "heat_effect_%": heat_pct.round(2)})
    if len(jack_heat) >= 5:
        # jackknife 90% band around the final-fit curves (same rule as the effect ranges)
        def band(arr, centre):
            arr = np.array(arr)
            n = len(arr)
            se = np.sqrt((n - 1) / n * np.sum((arr - arr.mean(axis=0)) ** 2, axis=0))
            return centre - 1.645 * se, centre + 1.645 * se
        lo, hi = band(jack_heat, heat_pct)
        heat_tab["low90"], heat_tab["high90"] = lo.round(2), hi.round(2)
        lo, hi = band(jack_ram, pct(p("ram0") + p("ram_sin") * np.sin(ang) + p("ram_cos") * np.cos(ang)))
        curves["ramadan_low90"] = np.where(ram_obs, lo, np.nan).round(2)
        curves["ramadan_high90"] = np.where(ram_obs, hi, np.nan).round(2)
    curves["recording_lag"] = int(args.billing_lag)
    curves.to_csv(os.path.join(args.out, "ramadan_and_season_by_month.csv"), index=False)
    heat_tab.to_csv(os.path.join(args.out, "heat_curve.csv"), index=False)
    taus = [(round(p(f"tau{k}"), 2), round(100 * softplus(p(f"slope{k}")), 2)) for k in (1, 2, 3)]
    with open(os.path.join(args.out, "parameters.json"), "w") as fjs:
        json.dump({n: float(v) for n, v in zip(final.NAMES, th)}, fjs, indent=2)

    if SHIFT_KEYS:
        rep.append("LEVEL SHIFTS (unexplained changes in the recorded volumes; NOT demand effects):")
        rep.append("  " + ", ".join(f"{k[-4:]}: {100 * (np.exp(final.p(th, k)) - 1):+.1f}%" for k in SHIFT_KEYS))
        rep.append("")
    rep.append("LEARNED EFFECTS (final fit on all months) with STABILITY CHECK")
    rep.append("  90% range from leaving out one year at a time; 'same sign' = share of refits that agree.")
    rep.append("  'not separable' = the event happens at the same time every year (or together with another "
               "event), so the data cannot tell its effect apart.")
    show = effects.copy()
    fmt = lambda v, u: "" if not np.isfinite(v) else (f"{v:+.2f}%" if u == "%" else f"{v:.2f}")
    show["estimate"] = [fmt(v, u) for v, u in zip(effects["estimate"], effects["unit"])]
    show["90% range"] = ["" if not np.isfinite(l) else f"{fmt(l, u)} .. {fmt(h, u)}"
                         for l, h, u in zip(effects["low90"], effects["high90"], effects["unit"])]
    show["same sign"] = ["" if not np.isfinite(v) else f"{v:.0f}%" for v in effects["same_sign_%"]]
    rep.append(show[["effect", "estimate", "90% range", "same sign", "verdict"]].to_string(index=False))
    rep.append("")
    rep.append("Heat hinges (threshold, extra % per degree above it): " +
               "; ".join(f"{t} -> +{s}%/deg" for t, s in sorted(taus)))
    if args.seasonal_memory:
        rep.append(f"Seasonal memory: {final.rho12(th):.2f} of last year's surprise (same month) carried over")
    if args.lag_mix:
        w_ = final.mix_w(th)
        rep.append(f"Recording mix: {100 * w_:.0f}% of a month's use is recorded in that month, "
                   f"{100 * (1 - w_):.0f}% in the next month (lag 0 = 100%, lag 1 = 0%)")
    rep.append("Ramadan effect for a full Ramadan month, by calendar month (%), only months where "
               "Ramadan fell in the data: " +
               ", ".join(f"{m}:{v:+.1f}" for m, v in zip(months, ram_m) if np.isfinite(v)))
    rep.append("Season profile (% vs average month): " +
               ", ".join(f"{m}:{v:+.1f}" for m, v in zip(months, season_pct)))
    rep.append("")
    rep.append("Read only the effects marked 'reliable' as findings. Effects of rare events (COVID, "
               "drought) rest on few months. Season and heat share information because "
               "temperature follows the season.")

    # ------------------------------------------------------------ figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 3, figsize=(16, 9))
        s_all = final.structural(th, X)
        dates = pd.PeriodIndex(df["date"], freq="M").to_timestamp()
        ax[0, 0].plot(dates, vol / 1e6, label="actual", lw=1)
        ax[0, 0].plot(dates, np.exp(s_all) * df["div_days"].values / 1e6, label="KGA-Net (structure)", lw=1)
        if flagged.any():
            ax[0, 0].scatter(dates[flagged], vol[flagged] / 1e6, color="red", s=18, zorder=5,
                             label="abnormal month (cleaned)")
        ax[0, 0].set_title("Monthly volume (million m3)"); ax[0, 0].legend()
        ax[0, 1].plot(Tgrid, heat_pct); ax[0, 1].set_title(f"Heat response (%) vs {temp_col}")
        ax[0, 2].bar(months[ram_obs], ram_m[ram_obs]); ax[0, 2].axhline(0, color="k", lw=0.5)
        ax[0, 2].set_xticks(months)
        ax[0, 2].set_title("Ramadan effect by calendar month (%)")
        ax[1, 0].bar(months, season_pct); ax[1, 0].set_title("Normal seasonal pattern (%)")
        ev = effects[(effects["unit"] == "%") & effects["estimate"].notna()]
        err = np.where(ev["low90"].notna(), (ev["high90"] - ev["low90"]) / 2, 0)
        cols = ["tab:green" if v == "reliable" else "tab:gray" for v in ev["verdict"]]
        ax[1, 1].barh(ev["effect"].str.slice(0, 34), ev["estimate"], xerr=err, color=cols, capsize=3)
        ax[1, 1].axvline(0, color="k", lw=0.5)
        ax[1, 1].set_title("Effects (%), green = reliable, bars = 90% range")
        if len(fcs):
            fd = pd.PeriodIndex(fcs["date"], freq="M").to_timestamp()
            ax[1, 2].plot(fd, fcs["actual"] / 1e6, "k", label="actual")
            ax[1, 2].plot(fd, fcs["kga_net"] / 1e6, label="KGA-Net")
            ax[1, 2].fill_between(fd, fcs["kga_lo80"] / 1e6, fcs["kga_hi80"] / 1e6, alpha=0.2)
            ax[1, 2].plot(fd, fcs["sarima"] / 1e6, label="SARIMA", lw=0.8)
            ax[1, 2].plot(fd, fcs["seasonal_naive"] / 1e6, label="Seasonal naive", lw=0.8)
            ax[1, 2].legend(); ax[1, 2].set_title("Rolling 12-month forecasts")
            ax[1, 2].tick_params(axis="x", rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, "kga_net_overview.png"), dpi=150)
    except Exception as e:
        rep.append(f"(figure not written: {e})")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "report.txt"), "w", encoding="utf-8") as fr:
        fr.write("\n".join(rep) + "\n")
    print("\n".join(rep))
    print(f"\nResults written to the folder '{args.out}'")
    return args.out


CLEAN = ["--end", "2020-12", "--test-years", "2016", "2017", "2018", "2019", "2020", "--billing-lag", "1"]
FULL = ["--anomaly-years", "2021", "2022", "2023", "--test-years", "2024", "2025", "--billing-lag", "1"]
V3 = ["--seasonal-memory", "--lag-mix"]
MENU = {
    "1": ("MAIN (2008-2020, test 2016-2020) + EXTENDED (2008-2025 with 2021-2023 level shifts, test 2024-2025)  "
          "[recommended]", [CLEAN + ["--out", "kga_main_2008_2020"], FULL + ["--out", "kga_extended_2008_2025"]]),
    "2": ("MAIN analysis only (2008-2020)", [CLEAN + ["--out", "kga_main_2008_2020"]]),
    "3": ("EXTENDED analysis only (2008-2025)", [FULL + ["--out", "kga_extended_2008_2025"]]),
    "4": ("Sensitivity: main period without recording lag",
          [CLEAN[:-2] + ["--out", "kga_main_no_lag"]]),
    "5": ("KGA-Net v3: seasonal memory + estimated recording mix, MAIN + EXTENDED",
          [CLEAN[:-2] + V3 + ["--out", "kga_v3_main_2008_2020"],
           FULL[:-2] + V3 + ["--out", "kga_v3_extended_2008_2025"]]),
    "6": ("KGA-Net v3, one upgrade at a time (MAIN): seasonal memory only, then recording mix only",
          [CLEAN + ["--seasonal-memory", "--out", "kga_v3a_main_2008_2020"],
           CLEAN[:-2] + ["--lag-mix", "--out", "kga_v3b_lag_mix"]]),
    "7": ("Diagnose existing results (where does KGA-Net lose to SARIMA?)",
          [["--diagnose", "kga_main_2008_2020", "kga_extended_2008_2025", "kga_main_no_lag"]]),
}


def ensure_statsmodels():
    """SARIMA needs statsmodels. Install it for THIS Python if it is missing."""
    try:
        import statsmodels  # noqa: F401
        return True
    except ImportError:
        import subprocess
        print("statsmodels (needed for SARIMA) is missing for this Python:\n  " + sys.executable +
              "\nInstalling it now (one time only)...")
        r = subprocess.run([sys.executable, "-m", "pip", "install", "statsmodels"])
        try:
            import statsmodels  # noqa: F401,F811
            print("statsmodels installed.\n")
            return True
        except ImportError:
            print("Could not install statsmodels. Open cmd and type:\n  " + f'"{sys.executable}" -m pip install statsmodels')
            return False


ALL_FOLDERS = ["kga_final_main_climatology", "kga_final_extended", "kga_final_extended_climatology",
               "kga_f3_nomemory_main", "kga_f3_nomemory_extended", "kga_final_main_seed1", "kga_final_main_seed2",
               "kga_v3a_monthly_main", "kga_v3a_monthly_extended", "kga_v3a_fourier3_main",
               "kga_v3a_nodays_main", "kga_v3a_monthly_main_climatology",
               "kga_main_2008_2020", "kga_extended_2008_2025", "kga_main_no_lag",
               "kga_v3a_main_2008_2020", "kga_v3a_extended_2008_2025", "kga_v3a_main_climatology",
               "kga_v3a_seasonal_memory", "kga_v3b_lag_mix", "kga_v3_main_2008_2020", "kga_v3_extended_2008_2025"]
V3A = ["--seasonal-memory"]
# choice 8: v2 again (so that SARIMA and the combination are computed with the same Python), then the
# best v3 variant (recording lag 1 + seasonal memory) on both analyses and with climatology weather
SEASON_TESTS = [CLEAN + V3A + ["--season", "monthly", "--out", "kga_v3a_monthly_main"],
                FULL + V3A + ["--season", "monthly", "--out", "kga_v3a_monthly_extended"],
                CLEAN + V3A + ["--season", "fourier3", "--out", "kga_v3a_fourier3_main"],
                CLEAN + V3A + ["--no-day-adjust", "--out", "kga_v3a_nodays_main"],
                CLEAN + V3A + ["--season", "monthly", "--future-weather", "climatology",
                               "--out", "kga_v3a_monthly_main_climatology"],
                FULL + V3A + ["--out", "kga_v3a_extended_2008_2025"],
                FULL + ["--out", "kga_extended_2008_2025"]]
F3 = ["--season", "fourier3"]
FINAL_RUNS = [CLEAN + V3A + F3 + ["--future-weather", "climatology", "--out", "kga_final_main_climatology"],
              FULL + V3A + F3 + ["--out", "kga_final_extended"],
              FULL + V3A + F3 + ["--future-weather", "climatology", "--out", "kga_final_extended_climatology"],
              CLEAN + F3 + ["--out", "kga_f3_nomemory_main"],
              FULL + F3 + ["--out", "kga_f3_nomemory_extended"],
              CLEAN + V3A + F3 + ["--seed", "1", "--out", "kga_final_main_seed1"],
              CLEAN + V3A + F3 + ["--seed", "2", "--out", "kga_final_main_seed2"]]
CLIM = ["--future-weather", "climatology"]
NS = ["--no-stability"]                    # forecasting-only runs: skip the 18 refits
PAPER_RUNS = (
    # recording lag switched off, final model (forecasts) and model without seasonal memory (effects)
    [CLEAN[:-2] + V3A + F3 + CLIM + NS + ["--out", "kga_final_main_nolag"],
     FULL[:-2] + V3A + F3 + CLIM + NS + ["--out", "kga_final_extended_nolag"],
     CLEAN[:-2] + F3 + ["--out", "kga_f3_nomemory_main_nolag"],
     FULL[:-2] + F3 + ["--out", "kga_f3_nomemory_extended_nolag"],
     # effects with leave-one-year-out bands for Figure 5
     FULL + F3 + ["--out", "kga_f3_nomemory_extended"]]
    # ablation: one component switched off at a time, final model, climatology weather
    + [base + V3A + F3 + CLIM + NS + ["--drop", comp, "--out", f"kga_drop_{comp}_{tag}"]
       for comp in ("heat", "rain", "ramadan", "eids", "events")
       for base, tag in ((CLEAN, "main"), (FULL, "extended"))]
    # two more seeds for the headline runs
    + [base + V3A + F3 + CLIM + NS + ["--seed", s, "--out", f"kga_final_{tag}_climatology_seed{s}"]
       for s in ("1", "2") for base, tag in ((CLEAN, "main"), (FULL, "extended"))])
# the two headline runs whose forecasts benchmarks_ml.py and make_figures.py compare against
HEADLINE_RUNS = [CLEAN + V3A + F3 + CLIM + ["--out", "kga_final_main_climatology"],
                 FULL + V3A + F3 + CLIM + ["--out", "kga_final_extended_climatology"]]


# the effects run behind Figure 5 (model without seasonal memory, with leave-one-year-out bands)
EFFECTS_RUN = FULL + F3 + ["--out", "kga_f3_nomemory_extended"]


def ensure_headline_runs():
    """Run again any run whose results the benchmarks and figures need but cannot find
    (a result folder that was deleted or moved)."""
    needed = [(argv, "forecasts.csv") for argv in HEADLINE_RUNS] + [(EFFECTS_RUN, "heat_curve.csv")]
    for argv, fname in needed:
        out = argv[argv.index("--out") + 1]
        path = os.path.join(out, fname)
        ok = os.path.exists(path)
        if ok and fname == "heat_curve.csv":
            ok = "low90" in open(path, encoding="utf-8").readline()     # bands written by the new version
        if not ok:
            print(f"{path} not found: running {out} now (a few minutes)...")
            main(argv)


EVERYTHING = [CLEAN + ["--out", "kga_main_2008_2020"],
              FULL + ["--out", "kga_extended_2008_2025"],
              CLEAN[:-2] + ["--out", "kga_main_no_lag"],
              CLEAN + V3A + ["--out", "kga_v3a_main_2008_2020"],
              FULL + V3A + ["--out", "kga_v3a_extended_2008_2025"],
              CLEAN + V3A + ["--future-weather", "climatology", "--out", "kga_v3a_main_climatology"]]


def zip_results(folders, errors, name="kga_results_for_claude.zip"):
    """One zip with every result folder (and any error messages), ready to send."""
    import zipfile
    with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED) as z:
        for fold in folders:
            if not os.path.isdir(fold):
                continue
            for root, _, files in os.walk(fold):
                for fn in files:
                    pth = os.path.join(root, fn)
                    z.write(pth, os.path.relpath(pth, os.getcwd()))
        z.writestr("run_errors.txt", "\n\n".join(errors) if errors else "No errors.\n")
    return os.path.abspath(name)


def compare(folders):
    """Print the overall metrics of several runs side by side."""
    print("\n" + "=" * 70 + "\nCOMPARISON OF THE RUNS (average over test years)\n" + "=" * 70)
    for f in folders:
        path = os.path.join(f, "metrics_overall.csv")
        if os.path.exists(path):
            t = pd.read_csv(path, index_col=0)[["MAPE_%", "MASE", "coverage80_%"]]
            print(f"\n{os.path.basename(f)}\n{t.to_string()}")


def pause():
    try:
        input("\nPress Enter to close...")
    except EOFError:
        pass


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] != "--all":
        ensure_statsmodels()
        main()
    else:
        go_to_data_folder()
        ensure_statsmodels()
        MENU["8"] = ("EVERYTHING for the article: v2 (main, extended, no lag) + v3a (lag 1 + seasonal memory: "
                     "main, extended, climatology weather), and one zip to send to Claude  [recommended]",
                     EVERYTHING)
        MENU["10"] = ("FINAL MODEL (lag 1 + 3 harmonics + seasonal memory): climatology weather, extended, "
                      "without memory, two other seeds, and one zip  [done]", FINAL_RUNS)
        MENU["9"] = ("SEASON TESTS: monthly season, 3 harmonics, no day division (the March problem) "
                     "+ extended reruns with corrected intervals, and one zip", SEASON_TESTS)
        MENU["11"] = ("PAPER RUNS: no recording lag, ablation, seeds, Figure 5 bands, then XGBoost/LightGBM/GAM "
                      "(benchmarks_ml.py) and the figures (make_figures.py), and one zip  [run this now]",
                      PAPER_RUNS)
        MENU["11"] = (MENU["11"][0].replace("[run this now]", "[done]"), PAPER_RUNS)
        MENU["12"] = ("FINISH: headline runs again if missing, XGBoost/LightGBM/GAM with the tests against "
                      "KGA-Net, all figures, and one zip  [run this now]", [])
        MENU = dict(sorted(MENU.items(), key=lambda kv: int(kv[0])))
        if len(sys.argv) > 1:                       # --all: no question asked
            choice = "12"
        else:
            print("KGA-Net v3 - choose a run:")
            for k, (label, _) in MENU.items():
                print(f"  {k}  {label}")
            try:
                choice = input(f"Your choice (1-{len(MENU)}, Enter = 12): ").strip() or "12"
            except EOFError:
                choice = "12"
        label, runs = MENU.get(choice, MENU["12"])
        print(f"\n-> {label}\n")
        outs, errors = [], []
        for argv in runs:
            print("-" * 70 + f"\nRUN: {' '.join(argv)}\n" + "-" * 70)
            try:
                outs.append(main(argv))
            except SystemExit as e:
                errors.append(f"RUN {' '.join(argv)}\nstopped: {e}")
                print(f"Stopped: {e}")
            except Exception:
                import traceback
                errors.append(f"RUN {' '.join(argv)}\n{traceback.format_exc()}")
                print(errors[-1])
        outs = [o for o in outs if o]
        if len(outs) > 1:
            compare(outs)
        if choice in ("11", "12"):
            # benchmarks and figures, if their scripts sit next to this one
            here = os.path.dirname(os.path.abspath(__file__))
            sys.path.insert(0, here)
            for modname in ("benchmarks_ml", "make_figures"):
                if not os.path.exists(os.path.join(here, modname + ".py")):
                    errors.append(f"{modname}.py not found next to kga_net.py: step skipped")
                    print(errors[-1])
                    continue
                print("-" * 70 + f"\nRUN: {modname}.py\n" + "-" * 70)
                try:
                    __import__(modname).main()
                except SystemExit as e:
                    errors.append(f"{modname}: stopped: {e}")
                    print(errors[-1])
                except Exception:
                    import traceback
                    errors.append(f"{modname}\n{traceback.format_exc()}")
                    print(errors[-1])
        if choice in ("8", "9", "10", "11", "12"):
            extra = [a[a.index("--out") + 1] for a in PAPER_RUNS] + ["benchmarks_ml", "figures"]
            z = zip_results(ALL_FOLDERS + extra, errors)
            print("\n" + "=" * 70 + f"\nDONE. Send this file to Claude:\n  {z}\n" + "=" * 70)
        if errors:
            print(f"\n{len(errors)} run(s) had a problem; the messages are in run_errors.txt inside the zip.")
        pause()
