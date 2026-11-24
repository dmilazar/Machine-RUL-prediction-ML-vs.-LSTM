import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib.pyplot as plt
import pandas as pd
from common.data_preprocessing import load_data, add_train_rul, SETTING_COLS, SENSOR_COLS

FIG_DIR = Path(__file__).parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

train, test, rul = load_data("FD001")
train = add_train_rul(train, cap=None)

life = train.groupby("unit")["cycle"].max()
print(life.describe())


# 01_lifetimes.png figure shows shows how much lifetimes vary, which is the reason the uncapped 
# RUL is so hard to predict EARLY ON since nothing on the machines has started going wrong yet,
# meaning sensors are flat at the beginning for a long time, then start trending.
# One more indication is that: Lifetimes vary a lot, which is what histogram shows. 
# Two engines can look identical at cycle 50 while one has 300 cycles left and the other 120

# How to pick the cap value: read the bend (point where it starts rising trend) from the sensor plots
# to get a starting range, then try a few caps (e.g. 100, 125, 150) and compare validation scores.
plt.figure(figsize=(6, 4))
plt.hist(life, bins=20, edgecolor="black")
plt.xlabel("Engine lifetime (cycles)")
plt.ylabel("Number of engines")
plt.title("FD001 – train engine lifetimes")
plt.tight_layout()
plt.savefig(FIG_DIR / "01_lifetimes.png", dpi=120)
plt.close()


# Feature selection, step 1: find "dead" columns.
# Remove useless sensors: Std finds dead (constant) sensors. 
# A column with (near) zero std is constant, so it carries no information about RUL and can be dropped.
# We run standard deviation on all sensors and decide a treshold like 0.0001. If a sensor has std < 0.0001, 
# it is basically flat or a constant and not informative, so we can drop it.
std = train[SETTING_COLS + SENSOR_COLS].std().sort_values()
print(std.round(5))



# How do sensors change toward failure?
# One small plot per sensor; each colored line = one engine (first 10 train engines).
# X = RUL, flipped: left = far from failure, right = failure (RUL 0). Y = sensor value.
# What we see:
#   - Most sensors are flat early, then bend at ~RUL 100-150 which supports capping RUL at 125.
#   - Some rise near failure (s2, s3, s4, s11, s15, s17), some drop (s7, s12, s20, s21): both are useful.
#   - s6 just flips between 2 values, no trend -> useless, drop it.
#   - s9, s14 go up for some engines and down for others -> weaker, less reliable.
#   - Readings are noisy - sensor value jumps up and down randomly from one cycle to the next, -> models should
#     look at a window of cycles, not a single reading.
useful = [c for c in SENSOR_COLS if std[c] > 1e-4]
units = train["unit"].unique()[:10]

fig, axes = plt.subplots(len(useful) // 3 + 1, 3, figsize=(14, 3 * (len(useful) // 3 + 1)))
for ax, col in zip(axes.flat, useful):
    for u in units:
        d = train[train.unit == u]
        ax.plot(d["RUL"], d[col], lw=0.8)
    ax.invert_xaxis()
    ax.set_title(col)
    ax.set_xlabel("RUL")
for ax in axes.flat[len(useful):]:
    ax.axis("off")
plt.tight_layout()
plt.savefig(FIG_DIR / "02_sensor_trends.png", dpi=120)
plt.close()
