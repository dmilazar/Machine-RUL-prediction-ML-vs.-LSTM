from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

""" Loading and preprocessing script for FD001 """

DATA_DIR = Path(__file__).parent.parent / "data" / "CMAPSS"
# print(f"Loading data from {DATA_DIR}")

# Define all column names for the dataset
INDEX_COLS   = ["unit", "cycle"]
SETTING_COLS = ["altitude", "mach", "throttle"]
SENSOR_COLS  = [f"s{i}" for i in range(1, 22)]
COLUMNS = INDEX_COLS + SETTING_COLS + SENSOR_COLS
# print(COLUMNS)

def load_data(subset="FD001", file_path: Path = DATA_DIR) -> pd.DataFrame:
    train = pd.read_csv(file_path / f"train_{subset}.txt", sep=r"\s+", header=None, names=COLUMNS, usecols=range(26))
    test = pd.read_csv(file_path / f"test_{subset}.txt", sep=r"\s+", header=None, names=COLUMNS, usecols=range(26))
    rul = pd.read_csv(file_path / f"RUL_{subset}.txt", sep=r"\s+", header=None, names=["RUL"])
    return train, test, rul


# BUILD target label Y - RUL labels for train
def add_train_rul(train, cap=125):
    """It adds a new column to the training dataset called RUL. Each value in this column is calculated by subtracting the 
    machine's current cycle from its last cycle (the failure point). If the result is above 125, it is capped at 125; otherwise, 
    the actual value is kept. That way, the model learns to predict the remaining useful life of each engine, 
    but it doesn't have to distinguish between very high RUL values that are not meaningful for prediction.

    Capping to 125 is basically outlier removal. The model doesn't need to learn to predict RUL values above 125, 
    because the sensors don't change much early in an engine's life, so the model can't distinguish between RUL 300 and RUL 200 anyway.

    Every train engine runs until it fails, so the last cycle of each unit is the failure point. That gives RUL = max_cycle − cycle.
    Cap it at 125: early in an engine's life the sensors don't change, so asking the model to tell "RUL 300" from "RUL 200" is impossible noise. 

    Why 125 specifically. It's roughly where degradation becomes visible in the FD001 sensors, and it's the value most papers use.
    It's a modeling choice, not a law.

    We can build this label only because train engines run all the way to failure. Test engines are cut off early, which is why their labels come from RUL_FD001.txt
    
    It builds the target label Y (what the model learns to predict) for the training data:
    X (input): what the engine looks like right now, i.e. the sensor readings at that cycle
    y (answer): how much life it had left at that moment

    HOW TO CALCULATE RUL:
    If an engine fails at cycle 192 and we're at cycle 150, then RUL = 192 − 150 = 42. At the failure cycle itself, RUL = 0.
    The cap doesn't detect degradation. It assumes that the last ~125 cycles of every engine are the degradation phase."""
    last_cycle = train.groupby("unit")["cycle"].transform("max") # finds each engine's last cycle (its failure point) and puts that value on every row of that engine
    train = train.copy()
    # add the RUL column to the train dataframe
    # subtracting last cycle from current cycle gives how many cycles were left at that moment
    # .clip(upper=cap) values > 125 are replaced with 125, Values ≤ 125 remain unchanged 
    # So the label starts dropping exactly 125 cycles before failure, at cycle = max_cycle − 125
    train["RUL"] = (last_cycle - cycle_col(train)).clip(upper=cap) 
    return train

def cycle_col(df):
    """Returns the cycle column from the dataframe."""
    return df["cycle"]


def add_test_rul(test, rul, cap=125):
    test = test.copy()
    rul = rul.copy()

    # RUL file has no unit ID: row order = unit (line 1 = unit 1), so add IDs 1..N to match test["unit"]
    rul["unit"] = np.arange(1, len(rul) + 1) 

    # each engine's last recorded cycle (where data stops, NOT failure), put on every row of that engine
    last_cycle = test.groupby("unit")["cycle"].transform("max")

    # end_rul is not the failure cycle. It's the RUL value from the RUL file: how many cycles were left when the recording stopped
    # .map() copies each unit's RUL value onto every row of that unit
    end_rul = test["unit"].map(rul.set_index("unit")["RUL"]) 

    # test["RUL"] = (last recorded cycle + cycles left after it) - current cycle of that row 
    # Then .clip(upper=cap) limits it, the same way as in train
    test["RUL"] = (end_rul + last_cycle - test["cycle"]).clip(upper=cap)
    return test


def find_useful_features(train, tol=1e-4): #0.0001
    """Detects if any of features is a constant column (std = 0) or practically constant
      (std < tol) and returns a list of useful features."""
    features = SENSOR_COLS + SETTING_COLS
    # Standard deviation (std) measures how much a column's values spread out around their average:
    # [5, 5, 5, 5] → std = 0 (never changes)
    # [5, 5.00001, 5, 4.99999] → std ≈ 0.00001 (practically constant)
    # [10, 30, 50, 80] → std ≈ 30 (changes a lot)
    std = train[features].std()
    return std[std > tol].index.tolist()
# print(f"Useful features: {find_useful_features(train)}")


def scale_features(train, test, features):
    """Puts all features on the same range. Every feature has mean 0 and std 1.
    scaled = (value - mean) / std"""
    # Learns the mean and std from train only, then applies to both train and test
    scaler = StandardScaler().fit(train[features]) 
    train, test = train.copy(), test.copy()
    train[features] = scaler.transform(train[features])
    test[features] = scaler.transform(test[features])
    return train, test, scaler


def prepare(subset="FD001", cap=125):
    train, test, rul = load_data(subset)
    train = add_train_rul(train, cap)
    test = add_test_rul(test, rul, cap)
    features = find_useful_features(train)
    train, test, scaler = scale_features(train, test, features)
    return train, test, features, scaler


if __name__ == "__main__":
    train, test, features, _ = prepare("FD001")
    print("train:", train.shape, "| units:", train.unit.nunique())
    print("test :", test.shape,  "| units:", test.unit.nunique())
    print("features kept:", len(features), features)
    print(train[["unit", "cycle", "RUL"]].head())
