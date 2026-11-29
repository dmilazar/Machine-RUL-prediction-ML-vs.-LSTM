from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common.metrics import rmse, nasa_score

SUBSET = "FD001"
ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(exist_ok=True)

MODELS = {
    "LightGBM": ROOT / "ML" / "results" / f"pred_{SUBSET}.csv",
    "LSTM": ROOT / "LSTM" / "results" / f"pred_{SUBSET}.csv",
}
STAGES = [0, 25, 50, 75, 100, 125]          # bins of true RUL
STAGE_LABELS = ["0-25 (critical)", "25-50", "50-75", "75-100", "100-125 (healthy)"]


# Step 1 - load predictions and compute per-engine error
def load():
    frames = []
    for name, path in MODELS.items():
        df = pd.read_csv(path)
        df["model"] = name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["error"] = df["pred"] - df["true"]          # > 0 late (dangerous), < 0 early (safe)
    d = df["error"]
    df["nasa"] = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)
    return df


# Step 2 - overall metrics and bias
def summary_table(df):
    rows = []
    for name, g in df.groupby("model", sort=False):
        rows.append({
            "model": name,
            "RMSE": rmse(g["true"], g["pred"]),
            "NASA score": nasa_score(g["true"], g["pred"]),
            "MAE": g["error"].abs().mean(),
            "mean error (bias)": g["error"].mean(),
            "late predictions": int((g["error"] > 0).sum()),
            "late by > 20 cycles": int((g["error"] > 20).sum()),
        })
    return pd.DataFrame(rows).set_index("model").round(2)


# Step 3 - predicted vs true
def plot_pred_vs_true(df):
    fig, axes = plt.subplots(1, len(MODELS), figsize=(11, 5), sharey=True)
    for ax, (name, g) in zip(axes, df.groupby("model", sort=False)):
        ax.scatter(g["true"], g["pred"], s=18, alpha=0.7)
        ax.plot([0, 125], [0, 125], "k--", lw=1, label="perfect")
        ax.fill_between([0, 125], [0, 125], [125, 250], color="red", alpha=0.06, label="late (dangerous)")
        ax.set_xlim(0, 130); ax.set_ylim(0, 130)
        ax.set_title(f"{name} – RMSE {rmse(g['true'], g['pred']):.2f}")
        ax.set_xlabel("True RUL")
        ax.legend(loc="upper left")
    axes[0].set_ylabel("Predicted RUL")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"01_pred_vs_true_{SUBSET}.png", dpi=120)
    plt.close()


# Step 4 - engines sorted by true RUL
def plot_sorted_engines(df):
    plt.figure(figsize=(12, 4.5))
    truth = df[df.model == list(MODELS)[0]].sort_values("true")
    order = truth["unit"].values
    x = np.arange(len(order))
    plt.plot(x, truth["true"].values, "k-", lw=2, label="true RUL")
    for name, g in df.groupby("model", sort=False):
        g = g.set_index("unit").loc[order]
        plt.scatter(x, g["pred"], s=14, label=name)
    plt.xlabel("Test engines (sorted by true RUL)")
    plt.ylabel("RUL")
    plt.title(f"Predictions per engine ({SUBSET})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"02_sorted_engines_{SUBSET}.png", dpi=120)
    plt.close()


# Step 5 - error distribution (early vs late)
def plot_error_hist(df):
    bins = np.arange(-60, 65, 5)
    plt.figure(figsize=(8, 4.5))
    for name, g in df.groupby("model", sort=False):
        plt.hist(g["error"], bins=bins, alpha=0.5, label=name, edgecolor="black")
    plt.axvline(0, color="k", lw=1)
    plt.xlabel("Prediction error = predicted − true  (← early | late →)")
    plt.ylabel("Number of engines")
    plt.title(f"Error distribution ({SUBSET})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"03_error_hist_{SUBSET}.png", dpi=120)
    plt.close()


# Step 6 - error by life stage
def by_life_stage(df):
    df = df.copy()
    df["stage"] = pd.cut(df["true"], STAGES, labels=STAGE_LABELS, include_lowest=True)
    table = df.groupby(["stage", "model"], observed=True).apply(
        lambda g: pd.Series({
            "engines": len(g),
            "RMSE": rmse(g["true"], g["pred"]),
            "bias": g["error"].mean(),
        }), include_groups=False,
    ).round(2).unstack("model")

    rm = table["RMSE"][list(MODELS)]
    rm.plot(kind="bar", figsize=(8, 4.5), edgecolor="black")
    plt.ylabel("RMSE (cycles)")
    plt.xlabel("True RUL range (life stage)")
    plt.title(f"Error by life stage ({SUBSET})")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"04_rmse_by_stage_{SUBSET}.png", dpi=120)
    plt.close()
    return table


# Step 7 - worst engines
def worst_engines(df, n=5):
    out = {}
    for name, g in df.groupby("model", sort=False):
        out[name] = g.sort_values("nasa", ascending=False).head(n)[
            ["unit", "true", "pred", "error", "nasa"]].round(1)
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", None)
    df = load()

    print("=== Overall ===")
    print(summary_table(df), "\n")

    print("=== By life stage (true RUL at last cycle) ===")
    print(by_life_stage(df), "\n")

    total = df.groupby("model", sort=False)["nasa"].sum()
    for name, w in worst_engines(df).items():
        share = 100 * w["nasa"].sum() / total[name]
        print(f"=== {name}: 5 worst engines by NASA score ({share:.0f}% of total score) ===")
        print(w.to_string(index=False), "\n")

    plot_pred_vs_true(df)
    plot_sorted_engines(df)
    plot_error_hist(df)
    print(f"saved plots to {OUT_DIR}")