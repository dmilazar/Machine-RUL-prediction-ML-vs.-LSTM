import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root, so `common` is importable
from common.data_preprocessing import prepare, SETTING_COLS

WINDOW = 30  # how many cycles to look back for each sample

"""LightGBM sees one row at a time, so history was given to it through rolling features.
The LSTM doesn't read one row at a time like LightGBM does.
It reads a SEQUENCE: the last 30 cycles of an engine, in order, and predicts RUL
at the last cycle. The LSTM learns the "recent history" on its own, so it does not
need hand-made rolling features, only the raw scaled features.

One sample = a (30, n_features) block of 30 consecutive cycles of ONE engine.
Its label = the RUL at the last of those 30 cycles."""

def pad_front(a, window):
    """Make sure an engine has at least `window` cycles by copying its FIRST row
    to the front until it is long enough. Engines that are already long enough
    are returned unchanged.

    Why: every sample must be exactly 30 cycles long. Some test engines are short
    (in FD002/FD004 some have fewer than 30 cycles), so we fill the missing
    "past" with the engine's first known reading (it was healthy back then).

    e.g. window=6, readings [1, 2, 3]  ->  [1, 1, 1, 1, 2, 3]
    """
    if len(a) >= window:
        return a
    pad = np.repeat(a[:1], window - len(a), axis=0)
    return np.concatenate([pad, a], axis=0)


def make_windows(df, feats, window=WINDOW):
    """Cut every engine into ALL possible 30-cycle windows (sliding by 1 cycle).
    Used for TRAINING: every cycle (from cycle 30 on) becomes one training sample.

    For one engine with 192 cycles:
        window 1: cycles   1-30   -> label = RUL at cycle 30
        window 2: cycles   2-31   -> label = RUL at cycle 31
        ...
        window 163: cycles 163-192 -> label = RUL at cycle 192 (= 0)
    (192 - 30 + 1 = 163 windows)

    Windows never mix engines: each engine (groupby "unit") is cut separately.
    Assumes rows are sorted by cycle inside each engine.

    Returns:
        x:     (n_windows, window, n_features)  inputs, e.g. (17731, 30, 17) on FD001
        y:     (n_windows,)                     RUL at the last cycle of each window
        units: (n_windows,)                     which engine each window came from,
                                                needed to split folds by engine (like GroupKFold)
    """
    x, y, units = [], [], []
    for u, g in df.groupby("unit"):
        a = pad_front(g[feats].to_numpy(np.float32), window)
        # RUL is padded the same way so its rows stay lined up with `a`.
        # [:, None] turns it into a column (pad_front expects 2D), [:, 0] turns it back.
        r = pad_front(g["RUL"].to_numpy(np.float32)[:, None], window)[:, 0]
        # slide the window: `end` is the cycle (position) where each window stops
        for end in range(window, len(a) + 1):
            x.append(a[end - window:end])
            y.append(r[end - 1])
            units.append(u)
    return np.stack(x), np.array(y, dtype=np.float32), np.array(units)


def last_windows(df, feats, window=WINDOW):
    """Take only the LAST 30 cycles of each engine: one sample per engine.
    Used for TESTING. It is the LSTM version of `test_last` in ML/features.py.

    Each test engine's recording stops before it fails, and the dataset gives the
    true RUL only at that last cycle. So the question is: "here are this engine's
    latest 30 cycles, how many cycles does it have left?"

    Returns:
        x:     (n_engines, window, n_features)  e.g. (100, 30, 17) on FD001
        y:     (n_engines,)                     true RUL at each engine's last cycle
        units: (n_engines,)                     engine id
    """
    x, y, units = [], [], []
    for u, g in df.groupby("unit"):
        a = pad_front(g[feats].to_numpy(np.float32), window)
        x.append(a[-window:])
        y.append(g["RUL"].iloc[-1])
        units.append(u)
    return np.stack(x), np.array(y, dtype=np.float32), np.array(units)


class RULDataset(Dataset):
    """Wraps the numpy windows so PyTorch can use them.

    PyTorch doesn't train on numpy arrays directly. It needs a Dataset: an object
    that can answer two questions:
        len(dataset)  -> how many samples are there?           (__len__)
        dataset[i]    -> give me sample i as (input, label)    (__getitem__)
    The DataLoader (see build_loaders) uses these two to pick samples and group
    them into batches.

    e.g. dataset[0] -> (X[0] of shape (30, 17), y[0] = 125.0)
    """
    def __init__(self, X, y):
        # torch.from_numpy turns numpy arrays into PyTorch tensors (shares memory, no copy)
        self.X = torch.from_numpy(X)  # (n_windows, window, n_features)
        self.y = torch.from_numpy(y)  # (n_windows,)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def split_units(train, val_frac=0.2, seed=42):
    """Split the training data into train / validation BY ENGINE.

    Randomly picks 20% of the engines (20 of 100 on FD001) for validation and
    keeps the other 80 for training. All cycles of an engine go to the same side,
    for the same reason we used GroupKFold in LightGBM: cycles of the same engine
    are almost identical, so splitting by row would leak between train and validation.

    The validation set is used to watch the LSTM while it trains (early stopping,
    picking the best epoch). The real test set is not touched here.
    seed=42 -> the same 20 engines are picked every run.

    Unlike LightGBM, there is only ONE split here, not 5 folds: training an LSTM
    5 times would be slow, so a single validation split is the usual trade-off.
    """
    units = train["unit"].unique()
    rng = np.random.default_rng(seed)
    val_units = rng.choice(units, size=int(len(units) * val_frac), replace=False)
    is_val = train["unit"].isin(val_units)  # True for every row of a validation engine
    return train[~is_val], train[is_val]


def build_loaders(subset="FD001", window=WINDOW, batch_size=256, cap=125, seed=42):
    """Everything the LSTM needs, in one call (the LSTM version of build_features).

    Steps:
        1. prepare()        -> load, add RUL, drop useless sensors, scale
        2. split_units()    -> 80 train engines / 20 validation engines
        3. make_windows()   -> all 30-cycle windows for train and validation
           last_windows()   -> one window per test engine (its latest 30 cycles)
        4. DataLoader       -> serves the windows in batches of 256

    Why batches? The LSTM doesn't learn from all 14,070 windows at once (too much
    memory) or one at a time (too slow and noisy). It takes 256 windows, makes
    predictions, measures the error, updates its weights, and moves to the next 256.
    One pass over all batches = one EPOCH.

    shuffle=True only for training: the order of samples changes every epoch, so
    the model doesn't see engine 1, then engine 2... in the same order each time
    and learn that order. Validation and test are only scored, so order doesn't matter.

    On FD001 (window=30):
        train: 14,070 windows -> 55 batches of (256, 30, 17)
        val:    3,661 windows -> 15 batches
        test:     100 windows ->  1 batch  of (100, 30, 17)

    Returns:
        train_loader, val_loader, test_loader
        te_units: engine id for each test sample (to match predictions to engines)
        feats:    feature column names (17 on FD001)
    """
    train, test, feats, _ = prepare(subset, cap)
    tr_df, va_df = split_units(train, seed=seed)

    X_tr, y_tr, _ = make_windows(tr_df, feats, window)
    X_va, y_va, _ = make_windows(va_df, feats, window)
    X_te, y_te, te_units = last_windows(test, feats, window)

    train_loader = DataLoader(RULDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(RULDataset(X_va, y_va), batch_size=batch_size)
    test_loader = DataLoader(RULDataset(X_te, y_te), batch_size=batch_size)
    return train_loader, val_loader, test_loader, te_units, feats


if __name__ == "__main__":
    tr, va, te, te_units, feats = build_loaders("FD001")
    xb, yb = next(iter(tr))
    print("features:", len(feats))
    print("train windows:", len(tr.dataset), "| val windows:", len(va.dataset),
          "| test engines:", len(te.dataset))
    print("one batch X:", tuple(xb.shape), "| y:", tuple(yb.shape))
