import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root, so `common` and `ML` are importable

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from common.metrics import evaluate, rmse
from ML.features import build_features

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(exist_ok=True)
SUBSET = "FD001"
CAP = 125

"""LightGBM builds many small decision trees one after another, and each new tree 
corrects the errors of the previous ones.

Each tree is a flowchart of yes/no questions like "is s11_mean_5 > 47.9? is cycle > 150?" that ends with a guess.
Tree 1 makes a rough RUL guess.
Tree 2 looks at where tree 1 was wrong and tries to correct those mistakes.
Tree 3 corrects what's still wrong, and so on."""
PARAMS = dict(
    objective="regression", # what to predict
    learning_rate=0.03, # how much of each tree's correction actually gets used. At 0.03, each tree fixes only 3% of the remaining error
    num_leaves=31, # each tree can end in at most 31 final answers
    min_child_samples=50, # each final answer must be based on at least 50 training rows
    subsample=0.8, # each tree sees a random 80% of the rows
    subsample_freq=1, # how often to resample the rows. 1 means every tree gets a new random sample of rows
    colsample_bytree=0.8, # each tree sees a random 80% of the columns, rolling features are very similar to each other, so this pushes the model to use different ones instead of leaning on a single column
    reg_lambda=1.0, # pulls the leaf values toward 0, so no single tree can make a big, extreme correction, penalizes extreme values in the tree leaves
    n_estimators=3000, # maximum number of trees to build
    random_state=42, # fixes the randomness, so we get the same result every run
    verbose=-1, # turns off LightGBM's log messages
)


def cross_validate(train, feats, n_splits=5):
    """Check how good the model is and find the best number of trees (n_estimators).

    Why cross-validation? A single train/validation split isn't reliable.
    The score depends on which engines land in the validation set. Easy engines
    give a low RMSE and hard ones a high RMSE, so luck affects the result.

    GroupKFold splits the 100 training engines into 5 groups (~20 engines each):
        Fold 1: validate=[g1]  train=[g2,g3,g4,g5]
        Fold 2: validate=[g2]  train=[g1,g3,g4,g5]
        ...
        Fold 5: validate=[g5]  train=[g1,g2,g3,g4]
    Every engine is validated exactly once. Averaging the 5 RMSEs is a more
    reliable estimate. Whole engines stay together, because cycles of the same
    engine are almost identical and would leak between train and validation.

    Finding n_estimators (number of trees):
    PARAMS allows up to 3000 trees, but too many trees start memorizing noise.
    In each fold, early stopping adds trees one by one and checks the validation
    RMSE after each. When 100 trees in a row bring no improvement, it stops and
    remembers the best point (best_iteration_):
        trees:     100    300    500    700    800    900
        val RMSE: 22.0   16.5   15.2   15.0   15.1   15.3   <- best = 700
    Each fold finds its own best number (e.g. 712, 655, 790, 701, 742), and
    we return their average (e.g. 720). train_final() then builds exactly that
    many trees on all 100 engines. It has no validation set to tell it when
    to stop, so it needs this number from here.

    The real test set (test_FD001) is not used here. It is scored only once, at the end.

    Returns:
        int: the average best number of trees across folds -> n_estimators for train_final().
    """
    x, y, groups = train[feats], train["RUL"], train["unit"]
    best_iters, fold_rmse = [], []
    for fold, (tr, va) in enumerate(GroupKFold(n_splits).split(x, y, groups), 1):
        model = lgb.LGBMRegressor(**PARAMS)
        model.fit(
            x.iloc[tr], y.iloc[tr],
            eval_set=[(x.iloc[va], y.iloc[va])], 
            callbacks=[lgb.early_stopping(100, # stops training at the right moment, before the model starts getting worse
            verbose=False)],
        )
        r = rmse(y.iloc[va], model.predict(x.iloc[va]))
        best_iters.append(model.best_iteration_)
        fold_rmse.append(r)
        print(f"fold {fold} | best iteration: {model.best_iteration_:4d} | val RMSE: {r:6.2f}")
    print(f"CV RMSE: {np.mean(fold_rmse):.2f} ± {np.std(fold_rmse):.2f}\n")
    return int(np.mean(best_iters))



def train_final(train, feats, n_estimators):
    """Train the final model on ALL 100 training engines.
    Cross-validation gave the best number of trees (n_estimators),
    so no validation set or early stopping is needed here. We use every
    engine to learn as much as possible. This model is then scored once on the test set.

    fit(X, y): X = feature columns (inputs), y = RUL (the answer to learn)."""
    model = lgb.LGBMRegressor(**{**PARAMS, "n_estimators": n_estimators})
    model.fit(train[feats], train["RUL"])
    return model



def plot_importance(model, feats, top=20):
    """Chart shows which columns/features the model relied on most to predict RUL.

    Every tree is made of yes/no questions like "is s11_mean_10 > 47.9?" Each question 
    splits the rows into two groups and makes the predictions a bit more accurate.
    Gain is how much more accurate each question made them.
    LightGBM adds up the gain from every question that used each column, across all trees:
        s11_mean_10  → used in many splits, each one fixed a lot of error → huge total gain
        cycle        → useful                                             → medium gain
        s6           → barely helped                                      → tiny gain
        
    Why it's useful:
        - It checks rolling features. If columns like s11_mean_10 and s4_mean_10 are at the top, ahead of the raw s11 and s4, that shows the smoothing helped.
        - It shows which sensors matter."""
    imp = pd.Series(model.booster_.feature_importance("gain"), index=feats) # gets the total gain for every column and puts it in a Series with the column names,
    imp = imp.sort_values().tail(top) # sorts from smallest to largest and keeps the top 2
    plt.figure(figsize=(7, 6))
    plt.barh(imp.index, imp.values)
    # Draws a horizontal bar chart with one bar per column. Because the data is sorted smallest to largest, the most important column ends up at the top.
    plt.xlabel("Total gain")
    plt.title(f"LightGBM – top {top} features ({SUBSET})")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"importance_{SUBSET}.png", dpi=120)
    plt.close()


if __name__ == "__main__":
    train, test, test_last, feats = build_features(SUBSET, cap=CAP)

    n_trees = cross_validate(train, feats)
    model = train_final(train, feats, n_trees)

    y_true = test_last["RUL"].values
    y_pred = np.clip(model.predict(test_last[feats]), 0, CAP)
    evaluate(y_true, y_pred, f"LGBM {SUBSET}")

    pd.DataFrame({"unit": test_last["unit"].values, "true": y_true, "pred": y_pred}) \
        .to_csv(OUT_DIR / f"pred_{SUBSET}.csv", index=False)
    plot_importance(model, feats)
    print(f"saved predictions and importance plot to {OUT_DIR}")    
