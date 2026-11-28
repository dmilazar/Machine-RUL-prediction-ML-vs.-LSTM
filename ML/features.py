import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root, so `common` is importable
import pandas as pd
from common.data_preprocessing import prepare, SETTING_COLS


def add_rolling_features(df, cols, windows=(5, 10)):
    """At each cycle, the model gets one row of sensor readings and has to guess the RUL from it. 
    One reading on its own doesn't tell much, because sensors are noisy. 
    So we pick a window size (how far back to look) and add rolling (looking back at the last few cycles) 
    features, which are the mean and std of the last few cycles.

    Before, the model only saw "s11 is 48.00 right now."
    After, it also sees:
        "s11 has averaged 48.11 over the last 5 cycles"
        "s11 has averaged 48.05 over the last 10 cycles"
        "s11 has been fairly stable/unstable lately"
    That extra context helps the model make better RUL predictions. 

    ML models like random forest or XGBoost see one row at a time and have no memory of earlier cycles. 
    Rolling features put a summary of recent history into each row. 
    LSTM doesn't need this as much, because it reads sequences of cycles and remembers on its own."""
    df = df.sort_values(["unit", "cycle"]).copy()
    g = df.groupby("unit")[cols] # grup rows by machine unit, each unit gets all of its own rows (engine and all of it's cycles)
    new = []
    for w in windows:
        roll = g.rolling(w, min_periods=1) # rolling window of size w, min_periods=1 means that if there are fewer than w rows, it will still compute the mean/std using whatever rows are available
        m = roll.mean().reset_index(level=0, drop=True)
        s = roll.std().reset_index(level=0, drop=True).fillna(0) # std of a single value is NaN, so fill it with 0
        m.columns = [f"{c}_mean_{w}" for c in cols]
        s.columns = [f"{c}_std_{w}" for c in cols]
        new += [m, s]
    return pd.concat([df] + new, axis=1)


def build_features(subset="FD001", windows=(5, 10), cap=125):
    # Load the engine data, add the RUL column, drops sensors that never change, and scales
    # NOTE: after this, all values are SCALED (mean 0, std 1), not the original numbers.
    # e.g. s11 is around 0, not 47.5. Everything below works on these scaled values.
    train, test, base_feats, _ = prepare(subset=subset, cap=cap)
    sensors = [c for c in base_feats if c not in SETTING_COLS] # only sensor (useful features) columns, not settings

    # Add the rolling features to both sets
    # It has to be done to both sets, because the model must see the same kind of columns
    # when it's tested as when it was trained.
    # The rolling features are calculated from the scaled values, not the raw sensor numbers.
    train = add_rolling_features(train, sensors, windows=windows)
    test = add_rolling_features(test, sensors, windows=windows)

    roll_cols = [c for c in train.columns if "_mean_" in c or "_std_" in c]
    # feature_cols = the list of columns the model uses as inputs (X).
    # The model gets BOTH the raw values and the rolling values:
    #   base_feats -> 17 cols: 15 sensors (s2, s3, ... s21) + 2 settings (altitude, mach)
    #                 the current reading: what the sensor says RIGHT NOW
    #   "cycle"    ->  1 col : engine age, older engines usually have less life left
    #   roll_cols  -> 60 cols: 15 sensors x (mean, std) x (5, 10 windows)
    #                 recent history: what the sensor has been doing LATELY
    #   total      -> 78 input columns (FD001)
    # NOTE: altitude and mach are kept out of the rolling step but are still inputs here.
    # In FD001 they barely change, so they are mostly noise. To drop them, use
    # `sensors` instead of `base_feats` below.
    # unit (just an ID) and RUL (the answer) are NOT in this list on purpose.
    feature_cols = base_feats + ["cycle"] + roll_cols

    test_last = test.groupby("unit").tail(1)
    return train, test, test_last, feature_cols
