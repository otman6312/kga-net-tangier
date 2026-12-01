"""
Figures for the KGA-Net article (Tangier monthly water demand).

Put this file next to kga_net.py and run it (choice 11 of kga_net.py runs it automatically):
    python make_figures.py
It reads the data file and the result folders written by kga_net.py, benchmarks_ml.py and,
when available, the foundation-model notebook, and writes to the folder "figures":
    fig1_study_area_series.pdf   (a) location map, (b) monthly recorded consumption
    fig3_forecasts.pdf           actual and forecast consumption in the test years
    fig4_horizon.pdf             MAPE by forecast horizon
    fig5_heat_ramadan.pdf        heat response and Ramadan effect with 90% bands
    descriptive_statistics.csv   table of the variables for the Data section
plus a .png copy of each figure. The LaTeX file picks the PDFs up automatically.

To edit a figure: change the settings in the block "EDIT HERE" below and run the script again.
"""
import os
import subprocess
import sys
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# =============================================================================== EDIT HERE
OUT = "figures"
WIDTH_CM = 17.0                     # full text width of the journal page
FONT_PT = 8.5
COLORS = {"actual": "#000000", "KGA-Net": "#2a78d6", "SARIMA": "#eb6834", "Seasonal naive": "#1baf7a",
          "ML": "#eda100", "FM": "#e87ba4"}
STYLES = {"KGA-Net": ("-", "o"), "SARIMA": ("--", "s"), "Seasonal naive": (":", "^"),
          "ML": ("-.", "D"), "FM": ((0, (5, 1, 1, 1)), "v")}
MAIN_DIR, EXT_DIR = "kga_final_main_climatology", "kga_final_extended_climatology"
EFFECTS_DIR = "kga_f3_nomemory_extended"        # effects are read from the model without seasonal memory
ML_DIR, FM_DIR = "benchmarks_ml", "foundation_models"
# Map of panel (a): towns (name, latitude, longitude) and, if you have them, the dams.
TOWNS = [("Tangier", 35.7595, -5.8340), ("Asilah", 35.4650, -6.0340), ("Tetouan", 35.5785, -5.3684),
         ("Larache", 35.1932, -6.1557), ("Tanger Med port", 35.8870, -5.5000)]
DAMS = [  # add the dams here, e.g. ("Ibn Battouta", 35.xxxx, -5.xxxx), from Google Maps (right click)
]
MAP_EXTENT = (-6.45, -5.05, 34.95, 36.20)       # lon min, lon max, lat min, lat max
LAND_URL = "https://naciscdn.org/naturalearth/10m/physical/ne_10m_land.zip"
# =============================================================================================


def ensure(packages):
    missing = []
    for imp, pipname in packages:
        try:
            __import__(imp)
        except ImportError:
            missing.append(pipname)
    if missing:
        print("Installing " + ", ".join(missing) + " (one time only)...")
        subprocess.run([sys.executable, "-m", "pip", "install", *missing])


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": FONT_PT, "axes.titlesize": FONT_PT + 0.5, "axes.labelsize": FONT_PT,
                         "legend.fontsize": FONT_PT - 0.5, "xtick.labelsize": FONT_PT - 0.5,
                         "ytick.labelsize": FONT_PT - 0.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                         "grid.linewidth": 0.6, "axes.axisbelow": True, "pdf.fonttype": 42,
                         "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
    return plt


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    print(f"  written {OUT}/{name}.pdf and .png")


def mape(a, f):
    return 100 * np.mean(np.abs(f - a) / a)


# ---------------------------------------------------------------------------- data
def load_series():
    """Recorded volumes, abnormal months and drivers, as kga_net.py reads them (extended analysis)."""
    import kga_net as K
    from types import SimpleNamespace
    data = next((n for n in K.DATA_NAMES if os.path.exists(n)), None)
    if data is None:
        sys.exit("Data file not found: put make_figures.py next to kga_net.py and the data.")
    args = SimpleNamespace(data=data, shocks="shock_features_monthly_2008_2025.csv", start=None, end=None,
                           target="water_consumption", pop_column="pop_tanger_commune", billing_lag=0,
                           weather_window=1, marhaba=False, anomaly_years=[2021, 2022, 2023], no_day_adjust=False)
    df, X, y, vol, temp_col = K.load_data(args, [])
    flagged, ratio, _ = K.detect_billing_spikes(y, X)
    raw = K.read_table(data)
    raw["date"] = raw["date"].astype(str).str[:7]
    return df, vol, flagged, raw, temp_col


def descriptive_statistics(df, vol, raw, temp_col):
    d = df.copy()
    d["Consumption (million m3 per month)"] = vol / 1e6
    d["Consumption per inhabitant (L per day)"] = vol * 1000 / (d["pop_tanger_commune"] * d["n_days"])
    d["Population, Tangier commune (thousands)"] = d["pop_tanger_commune"] / 1e3
    raw_idx = raw.set_index("date")
    d["Mean daily maximum temperature (C)"] = raw_idx[temp_col].reindex(d["date"]).values
    rain_col = next((c for c in ("weather_precip", "precip_total", "precip") if c in raw.columns), None)
    if rain_col:
        d["Rainfall (mm per month)"] = raw_idx[rain_col].reindex(d["date"]).values
    cols = [c for c in d.columns if c[0].isupper() and "(" in c]
    tab = d[cols].describe().T[["count", "mean", "std", "min", "max"]].round(1)
    os.makedirs(OUT, exist_ok=True)
    tab.to_csv(os.path.join(OUT, "descriptive_statistics.csv"))
    print("  written figures/descriptive_statistics.csv")
    return tab


# ---------------------------------------------------------------------------- figure 1
def land_polygons():
    import shapefile
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "ne_10m_land.zip")
    if not os.path.exists(path):
        print("  downloading the coastline (Natural Earth, about 5 MB, one time only)...")
        urllib.request.urlretrieve(LAND_URL, path)
    x0, x1, y0, y1 = MAP_EXTENT
    polys = []
    with shapefile.Reader(path) as r:
        for shp in r.shapes():
            bx0, by0, bx1, by1 = shp.bbox
            if bx1 < x0 or bx0 > x1 or by1 < y0 or by0 > y1:
                continue
            pts = np.array(shp.points)
            for a, b in zip(shp.parts, list(shp.parts[1:]) + [len(pts)]):
                part = pts[a:b]
                if (part[:, 0].max() >= x0 and part[:, 0].min() <= x1
                        and part[:, 1].max() >= y0 and part[:, 1].min() <= y1):
                    polys.append(part)
    return polys


def fig1(plt, df, vol, flagged):
    from matplotlib.patches import Polygon
    w = WIDTH_CM / 2.54
    fig = plt.figure(figsize=(w, w * 0.42))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 2.1], wspace=0.3)
    ax = fig.add_subplot(gs[0])
    try:
        for part in land_polygons():
            ax.add_patch(Polygon(part, closed=True, facecolor="#efeee9", edgecolor="#8a8a85", lw=0.5))
        ax.set_facecolor("#dcebf7")
        for name, la, lo in TOWNS:
            big = name == "Tangier"
            ax.plot(lo, la, "o", ms=6 if big else 3.5, color=COLORS["KGA-Net"] if big else "#333333",
                    mec="white", mew=0.6, zorder=5)
            east = lo > MAP_EXTENT[0] + 0.62 * (MAP_EXTENT[1] - MAP_EXTENT[0])   # label to the left near the edge
            ax.annotate(name, (lo, la), xytext=(-4 if east else 4, 3), textcoords="offset points",
                        ha="right" if east else "left",
                        fontsize=FONT_PT - (0 if big else 1), fontweight="bold" if big else "normal")
        for name, la, lo in DAMS:
            ax.plot(lo, la, "v", ms=4.5, color=COLORS["SARIMA"], mec="white", mew=0.5, zorder=5)
            ax.annotate(name, (lo, la), xytext=(4, -8), textcoords="offset points", fontsize=FONT_PT - 1.5)
        ax.text(-5.58, 36.03, "Strait of Gibraltar", fontsize=FONT_PT - 1.5, style="italic", ha="center")
        ax.text(-6.30, 35.60, "Atlantic\nOcean", fontsize=FONT_PT - 1.5, style="italic", ha="center",
                color="#4a6f8f")
        ax.text(-5.30, 36.15, "SPAIN", fontsize=FONT_PT - 1.5, ha="center", color="#555555")
        ax.text(-5.75, 35.12, "MOROCCO", fontsize=FONT_PT - 1.5, ha="center", color="#555555")
        ax.set_xlim(MAP_EXTENT[0], MAP_EXTENT[1])
        ax.set_ylim(MAP_EXTENT[2], MAP_EXTENT[3])
        ax.set_aspect(1 / np.cos(np.radians(35.6)))
        ax.grid(False)
        ax.tick_params(labelsize=FONT_PT - 2)
        ax.set_xlabel("Longitude (°)", fontsize=FONT_PT - 1)
        ax.set_ylabel("Latitude (°)", fontsize=FONT_PT - 1)
    except Exception as e:                       # no internet or no pyshp: keep panel (b) only
        print(f"  map skipped ({str(e)[:80]}); check the internet connection and run again")
        ax.text(0.5, 0.5, "map not available\n(no internet?)", ha="center", va="center",
                transform=ax.transAxes, fontsize=FONT_PT - 1)
        ax.set_axis_off()
    ax.set_title("(a) Location", loc="left")

    ax = fig.add_subplot(gs[1])
    dates = pd.PeriodIndex(df["date"], freq="M").to_timestamp()
    ax.axvspan(pd.Timestamp("2021-01-01"), pd.Timestamp("2023-12-31"), color="#ececec", lw=0,
               label="Level-shift years")
    ax.plot(dates, vol / 1e6, color="#222222", lw=0.9, label="Recorded consumption")
    ax.plot(dates[flagged], vol[flagged] / 1e6, "o", ms=5, mfc="none", mec=COLORS["SARIMA"], mew=1.1,
            label="Abnormal month")
    ax.axvline(pd.Timestamp("2025-09-01"), color="#777777", ls="--", lw=0.8)
    ax.annotate("new operator", (pd.Timestamp("2025-09-01"), ax.get_ylim()[1]), xytext=(-3, -10),
                textcoords="offset points", ha="right", fontsize=FONT_PT - 1.5, color="#555555")
    ax.set_ylabel("Million m³ per month")
    ax.set_title("(b) Monthly recorded consumption, 2008–2025", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    save(fig, "fig1_study_area_series")
    plt.close(fig)


# ---------------------------------------------------------------------------- benchmark files
def read_forecasts(analysis, kga_dir):
    """KGA-Net, SARIMA and seasonal naive from kga_net.py, plus the best ML and the best foundation model."""
    path = os.path.join(kga_dir, "forecasts.csv")
    if not os.path.exists(path):
        return None, {}
    f = pd.read_csv(path)
    f["date"] = f["date"].astype(str)
    names = {"KGA-Net": "kga_net", "SARIMA": "sarima", "Seasonal naive": "seasonal_naive"}
    labels = {}
    for group, folder in (("ML", ML_DIR), ("FM", FM_DIR)):
        p = os.path.join(folder, f"forecasts_{analysis}.csv")
        if not os.path.exists(p):
            continue
        g = pd.read_csv(p)
        g["date"] = g["date"].astype(str)
        cand = [c for c in g.columns if c not in ("date", "actual", "abnormal", "h")
                and not c.endswith(("_lo80", "_hi80"))]
        g = g[["date"] + cand]
        m = f[["date", "actual"]].merge(g, on="date")
        if m.empty:
            continue
        best = min(cand, key=lambda c: mape(m["actual"].values, m[c].values))
        f = f.merge(g[["date", best]].rename(columns={best: group}), on="date", how="left")
        names[group] = group
        labels[group] = best
    return f, {"names": names, "labels": labels}


def group_labels():
    """Legend text for the best ML and foundation models, the same in both panels."""
    out = {}
    for group, folder, word in (("ML", ML_DIR, "Best ML"), ("FM", FM_DIR, "Best foundation model")):
        names = []
        for analysis, kdir in (("main", MAIN_DIR), ("extended", EXT_DIR)):
            _, info = read_forecasts(analysis, kdir)
            if info and group in info.get("labels", {}):
                n = pretty(info["labels"][group])
                if n not in names:
                    names.append(n)
        if names:
            out[group] = f"{word}: " + " / ".join(names)
    return out


def pretty(col):
    return {"xgboost": "XGBoost", "lightgbm": "LightGBM", "gam": "GAM", "chronos2": "Chronos-2",
            "chronos2_cov": "Chronos-2 with covariates", "chronos2_ft": "Chronos-2 fine-tuned",
            "timesfm25": "TimesFM 2.5", "timesfm25_cov": "TimesFM 2.5 with covariates",
            "moirai2": "Moirai 2.0"}.get(col, col.replace("_", " "))


# ---------------------------------------------------------------------------- figure 3
GROUP_LABELS = {}


def fig3(plt):
    import matplotlib.dates as mdates
    w = WIDTH_CM / 2.54
    fig, axes = plt.subplots(1, 2, figsize=(w, w * 0.36), gridspec_kw={"width_ratios": [2.5, 1], "wspace": 0.12},
                             sharey=False)
    done = False
    for ax, (analysis, folder, title) in zip(axes, (("main", MAIN_DIR, "(a) Main analysis, 2016–2020"),
                                                    ("extended", EXT_DIR, "(b) Extended analysis, 2024–2025"))):
        f, info = read_forecasts(analysis, folder)
        if f is None:
            ax.text(0.5, 0.5, f"{folder} not found", ha="center", transform=ax.transAxes)
            continue
        done = True
        d = pd.PeriodIndex(f["date"], freq="M").to_timestamp()
        ax.fill_between(d, f["kga_lo80"] / 1e6, f["kga_hi80"] / 1e6, color=COLORS["KGA-Net"], alpha=0.15, lw=0,
                        label="KGA-Net 80% interval")
        ax.plot(d, f["actual"] / 1e6, color="black", lw=1.0, marker="o", ms=2.2, label="Recorded")
        for lab, col in info["names"].items():
            if lab == "Seasonal naive":
                continue
            ls, mk = STYLES[lab]
            name = GROUP_LABELS.get(lab, lab)
            ax.plot(d, f[col] / 1e6, color=COLORS[lab], ls=ls, lw=1.1, label=name)
        for yr in sorted(set(d.year))[1:]:
            ax.axvline(pd.Timestamp(f"{yr}-01-01"), color="#cccccc", lw=0.6)
        if analysis == "main":
            ax.xaxis.set_major_locator(mdates.YearLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        else:
            ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("Million m³ per month")
    if done:
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=min(len(l), 3), frameon=False, bbox_to_anchor=(0.5, 1.2))
    save(fig, "fig3_forecasts")
    plt.close(fig)


# ---------------------------------------------------------------------------- figure 4
def fig4(plt):
    w = WIDTH_CM / 2.54
    fig, axes = plt.subplots(1, 2, figsize=(w, w * 0.34), gridspec_kw={"wspace": 0.22})
    for ax, (analysis, folder, title) in zip(axes, (("main", MAIN_DIR, "(a) Main analysis, 2016–2020"),
                                                    ("extended", EXT_DIR, "(b) Extended analysis, 2024–2025"))):
        f, info = read_forecasts(analysis, folder)
        if f is None:
            continue
        f["h"] = pd.PeriodIndex(f["date"], freq="M").month
        for lab, col in info["names"].items():
            hz = f.groupby("h").apply(lambda d, c=col: mape(d["actual"].values, d[c].values))
            ls, mk = STYLES[lab]
            name = GROUP_LABELS.get(lab, lab)
            ax.plot(hz.index, hz.values, color=COLORS[lab], ls=ls, marker=mk, ms=3.2, lw=1.2, label=name)
        ax.set_xticks(range(1, 13))
        ax.set_xlabel("Horizon h (= calendar month)")
        ax.set_ylim(bottom=0)
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("MAPE (%)")
    h, l = axes[0].get_legend_handles_labels()
    if not l:
        print("  Figure 4 skipped: no forecasts found")
        plt.close(fig)
        return
    fig.legend(h, l, loc="upper center", ncol=min(len(l), 3), frameon=False, bbox_to_anchor=(0.5, 1.16))
    save(fig, "fig4_horizon")
    plt.close(fig)


# ---------------------------------------------------------------------------- figure 5
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def fig5(plt):
    hp = os.path.join(EFFECTS_DIR, "heat_curve.csv")
    rp = os.path.join(EFFECTS_DIR, "ramadan_and_season_by_month.csv")
    if not (os.path.exists(hp) and os.path.exists(rp)):
        print(f"  Figure 5 skipped: {EFFECTS_DIR} not found")
        return
    heat, ram = pd.read_csv(hp), pd.read_csv(rp)
    w = WIDTH_CM / 2.54
    fig, axes = plt.subplots(1, 2, figsize=(w, w * 0.34), gridspec_kw={"wspace": 0.3})
    ax = axes[0]
    T = heat.iloc[:, 0]
    if "low90" in heat:
        ax.fill_between(T, heat["low90"], heat["high90"], color=COLORS["KGA-Net"], alpha=0.18, lw=0,
                        label="90% leave-one-year-out range")
    ax.plot(T, heat["heat_effect_%"], color=COLORS["KGA-Net"], lw=1.6, label="Fitted heat response")
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_xlabel("Monthly mean of daily maximum temperature (°C)")
    ax.set_ylabel("Change in demand (%)")
    ax.set_title("(a) Heat response f(T)", loc="left")
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1]
    lag = int(ram["recording_lag"].iloc[0]) if "recording_lag" in ram else 0
    r = ram[ram["ramadan_observed"].astype(str).str.lower() == "true"].copy()
    r["ramadan_month"] = (r["month"] - 1 - lag) % 12 + 1          # month in which Ramadan fell
    r = r.sort_values("ramadan_month")
    x = np.arange(len(r))
    y = r["ramadan_full_month_%"].values
    if "ramadan_low90" in r:
        err = np.vstack([y - r["ramadan_low90"].values, r["ramadan_high90"].values - y])
        ax.errorbar(x, y, yerr=err, fmt="o", color=COLORS["KGA-Net"], ecolor=COLORS["KGA-Net"],
                    elinewidth=1.0, capsize=2.5, ms=4, label="Effect and 90% range")
    else:
        ax.plot(x, y, "o", color=COLORS["KGA-Net"], ms=4)
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([MONTHS[m - 1] for m in r["ramadan_month"]])
    ax.set_xlabel("Calendar month in which Ramadan fell")
    ax.set_ylabel("Change in demand (%)")
    ax.set_title("(b) Ramadan effect by season", loc="left")
    save(fig, "fig5_heat_ramadan")
    plt.close(fig)


def main():
    import kga_net as K
    K.go_to_data_folder()
    ensure([("matplotlib", "matplotlib"), ("shapefile", "pyshp")])
    K.ensure_headline_runs()
    plt = setup_matplotlib()
    print("Making the figures...")
    global GROUP_LABELS
    GROUP_LABELS = group_labels()
    df, vol, flagged, raw, temp_col = load_series()
    descriptive_statistics(df, vol, raw, temp_col)
    for name, step in (("Figure 1", lambda: fig1(plt, df, vol, flagged)), ("Figure 3", lambda: fig3(plt)),
                       ("Figure 4", lambda: fig4(plt)), ("Figure 5", lambda: fig5(plt))):
        try:
            step()
        except Exception as e:
            print(f"  {name} failed: {e}")
    print(f"Figures written to the folder '{os.path.abspath(OUT)}'. Copy that folder next to the .tex file.")


if __name__ == "__main__":
    main()
