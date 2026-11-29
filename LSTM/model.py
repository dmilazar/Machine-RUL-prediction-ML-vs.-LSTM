import torch
from torch import nn


class LSTMRegressor(nn.Module):
    """The LSTM model: reads a 30-cycle window and predicts one RUL number.

    Two parts:
      1. self.lstm -> the "reader". Goes through the 30 cycles IN ORDER, one by one,
         and keeps a memory (hidden state) of what it has seen so far. After the
         last cycle, that memory is a summary of the whole window: e.g. "sensors
         have been drifting up for a while", like the rolling features did by hand.
      2. self.head -> the "decision maker". Turns that summary into one RUL number.

    Data flow for one batch (FD001):
        input           (256, 30, 17)   256 windows x 30 cycles x 17 features
        -> LSTM         (256, 30, 64)   a 64-number memory after every cycle
        -> last cycle   (256, 64)       keep only the memory after cycle 30
        -> head         (256, 1)        one number per window
        -> squeeze      (256,)          one RUL per window

    nn.Module is the base class for every PyTorch model. It keeps track of all
    the weights inside, so the optimizer can find and update them.
    ~56,600 trainable weights in total with the default settings.
    """
    def __init__(self, n_features, hidden=64, num_layers=2, dropout=0.2):
        super().__init__()  # sets up nn.Module, required before adding layers
        self.lstm = nn.LSTM(
            input_size = n_features,  # numbers per cycle (17 features)
            hidden_size=hidden,       # size of the memory: 64 numbers summarizing the history so far.
                                      # bigger = can learn more complex patterns, but overfits more easily
            num_layers=num_layers,    # 2 LSTMs stacked: the 2nd reads the 1st's outputs and
                                      # can find patterns in the patterns
            batch_first=True,         # input shape is (batch, time, features), matching our windows.
                                      # PyTorch's default is (time, batch, features)
            dropout=dropout if num_layers > 1 else 0.0  # dropout BETWEEN the stacked layers,
                                      # so it only exists with 2+ layers
        )

        # nn.Sequential = layers applied one after another
        self.head = nn.Sequential(
            nn.Dropout(dropout),    # while training, randomly zeroes 20% of the 64 numbers,
                                    # so the model can't rely on any single one (fights overfitting).
                                    # Turned off automatically in model.eval()
            nn.Linear(hidden, 32),  # combines the 64 memory numbers into 32 new ones (weighted sums)
            nn.ReLU(),              # keeps positives, sets negatives to 0. Without it, the two
                                    # Linear layers would collapse into one simple weighted sum
            nn.Linear(32, 1),       # combines the 32 into the final single number: the RUL
        )


    def forward(self, x):
        """What happens when you call model(x). PyTorch calls this for you."""
        out, _ = self.lstm(x)  # out: (batch, time, hidden) - one output per cycle
        # keep only the last cycle: (batch, hidden). By then the LSTM has read all 30
        # cycles, so this memory summarizes the whole window. We predict RUL at that cycle.
        last = out[:, -1, :]
        # squeeze(-1) drops the size-1 last dimension: (batch, 1) -> (batch,),
        # so it has the same shape as the labels y
        return self.head(last).squeeze(-1)   # (batch,) - one RUL per window
