import copy
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root, so `common` and `LSTM` are importable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from common.metrics import evaluate
from LSTM.dataset import build_loaders
from LSTM.model import LSTMRegressor

SUBSET = "FD001"
CAP = 125
WINDOW = 30
BATCH_SIZE = 256
LR = 1e-3              # learning rate: how big a step the weights take on each update (0.001).
                       # Same idea as LightGBM's learning_rate: too big = jumps around, too small = slow
MAX_EPOCHS = 200       # upper limit of passes over the training data (like n_estimators=3000)
PATIENCE = 15          # stop after this many epochs without val improvement
SEED = 42

OUT_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR.mkdir(exist_ok=True)


def set_seed(seed):
    """Same seed -> same weights, shuffling and dropout -> reproducible results."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    """One pass over ALL training batches (one epoch).

    For every batch of 256 windows, the same 5 steps:
        1. zero_grad  -> forget the gradients from the previous batch
        2. forward    -> model predicts RUL for the 256 windows
        3. loss       -> how wrong it was (MSE: mean of squared errors)
        4. backward   -> for EVERY weight, work out which direction to nudge it
                         to make the error smaller (the "gradient")
        5. step       -> nudge all weights a little in that direction (size set by LR)
    55 batches on FD001 -> the weights are updated 55 times per epoch.

    Returns the average training loss (MSE) over all samples in this epoch.
    """
    model.train()                                  
    total = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)          # move the batch to GPU if there is one
        optimizer.zero_grad()                      # 1. reset old gradients
        pred = model(x)                            # 2. forward pass
        loss = loss_fn(pred, y)                    # 3. MSE between prediction and label
        loss.backward()                            # 4. backprop: compute gradients
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # keep gradients from exploding
        optimizer.step()                           # 5. Adam updates the weights
        # loss is the AVERAGE over this batch; x len(y) turns it back into a sum, so the
        # last (smaller) batch doesn't count as much as a full one. .item() -> plain number
        total += loss.item() * len(y)
    return total / len(loader.dataset)


@torch.no_grad()                                   # no gradients needed -> faster, less memory
def evaluate_loss(model, loader, loss_fn, device):
    """Score the model on the validation set WITHOUT learning from it.
    Only steps 2 and 3 (predict + measure error), no backward/step, so weights don't change.
    Returns the average validation loss (MSE)."""
    model.eval()                                  
    total = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        total += loss_fn(model(x), y).item() * len(y)
    return total / len(loader.dataset)


@torch.no_grad()
def predict(model, loader, device):
    """Return the model's RUL predictions for every sample in the loader, as one numpy array.
    .cpu() moves results back from GPU, torch.cat joins the batches together."""
    model.eval()
    return torch.cat([model(x.to(device)).cpu() for x, _ in loader]).numpy()


def fit(model, train_loader, val_loader, device):
    """The full training loop, with early stopping. LSTM version of cross_validate + train_final.

    Repeats epochs: train on all training batches, then score on validation.
    - val loss improved?  -> save a copy of the weights (best_state), mark with *
    - no improvement?     -> count it (bad_epochs)
    - 15 epochs in a row without improvement (PATIENCE) -> stop
    At the end, the model goes BACK to the best saved weights, not the last ones.

    Same idea as early stopping in LightGBM, but counted in epochs instead of trees:
        epoch    train RMSE   val RMSE
          9        13.4        14.9  *   <- best, weights saved
         15        11.2        15.9      train keeps improving, val gets worse = memorizing
         24         9.4        17.0      15 epochs without a new best -> stop, go back to epoch 9

    Loss is MSE (squared cycles). The print shows ** 0.5 (square root) = RMSE in cycles.
    Returns the history of train/val loss per epoch (for the plot).
    """
    loss_fn = nn.MSELoss()   # what the model tries to make small: mean squared error
    # Adam = the rule for updating weights. It adapts the step size for each weight
    # on its own, so it works well without much tuning. The usual default choice.
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_val, best_state, bad_epochs = float("inf"), None, 0
    history = {"train": [], "val": []}

    for epoch in range(1, MAX_EPOCHS + 1):
        tr = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        va = evaluate_loss(model, val_loader, loss_fn, device)
        history["train"].append(tr)
        history["val"].append(va)

        if va < best_val:    # improvement -> remember these weights
            best_val, bad_epochs = va, 0
            # state_dict = all the model's weights. deepcopy makes a real copy, otherwise
            # it would keep changing as training continues
            best_state = copy.deepcopy(model.state_dict())
            mark = " *"
        else:
            bad_epochs += 1
            mark = ""
        print(f"epoch {epoch:3d} | train RMSE {tr ** 0.5:6.2f} | val RMSE {va ** 0.5:6.2f}{mark}")

        if bad_epochs >= PATIENCE:  # early stopping
            print(f"early stopping: no improvement for {PATIENCE} epochs")
            break

    model.load_state_dict(best_state)  # go back to the best epoch
    print(f"best val RMSE: {best_val ** 0.5:.2f}\n")
    return history


def plot_history(history):
    """Plot train and validation RMSE per epoch. Where the two lines start to split
    (train keeps going down, validation goes up) is where overfitting starts."""
    plt.figure(figsize=(7, 4))
    plt.plot(np.sqrt(history["train"]), label="train")
    plt.plot(np.sqrt(history["val"]), label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("RMSE (cycles)")
    plt.title(f"LSTM training curve ({SUBSET})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"history_{SUBSET}.png", dpi=120)
    plt.close()


if __name__ == "__main__":
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"   # use the GPU if there is one
    print("device:", device)

    train_loader, val_loader, test_loader, te_units, feats = build_loaders(
        SUBSET, WINDOW, BATCH_SIZE, CAP, SEED)

    model = LSTMRegressor(n_features=len(feats)).to(device)
    history = fit(model, train_loader, val_loader, device)

    y_true = test_loader.dataset.y.numpy()
    # RUL can't be below 0 or above the cap (125), so cut predictions into that range
    y_pred = np.clip(predict(model, test_loader, device), 0, CAP)
    evaluate(y_true, y_pred, f"LSTM {SUBSET}")

    pd.DataFrame({"unit": te_units, "true": y_true, "pred": y_pred}) \
        .to_csv(OUT_DIR / f"pred_{SUBSET}.csv", index=False)
    torch.save(model.state_dict(), OUT_DIR / f"lstm_{SUBSET}.pt")   # save weights to reuse later without retraining
    plot_history(history)
    print(f"saved predictions, model and training curve to {OUT_DIR}")
    