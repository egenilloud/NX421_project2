import numpy as np
import pandas as pd

# Mean Absolute Value
def mav(x):
    return np.mean(np.abs(x), axis=0)

# Standard Deviation
def std(x):
    return np.std(x, axis=0)

# Maximum Absolute Value
def maxav(x):
    return np.max(np.abs(x), axis=0)

# Root Mean Square
def rms(x):
    return np.sqrt(np.mean(x**2, axis=0))

# Waveform Length - Normlaized due to varying trial lengths
def wl(x):
    return np.mean(np.abs(np.diff(x, axis=0)), axis=0)

# Slope Sign Changes
def ssc(x):
    dx = np.diff(x, axis=0)
    return np.mean(dx[:-1] * dx[1:] < 0, axis=0)

def build_feature_dataset(emg, stimulus, repetition, features):
    """Extract the features (based on Exercise 11)"""

    stimulus = stimulus.flatten()
    repetition = repetition.flatten()

    rows = []

    for action in np.unique(stimulus):
        if action == 0:
            continue
        for rep in np.unique(repetition):
            if rep == 0:
                continue
            idx = (stimulus == action) & (repetition == rep)
            trial = emg[idx, :]
            if len(trial) == 0:
                continue
            row = {
                "movement": int(action),
                "repetition": int(rep)
            }
            for name, feature in features.items():
                values = feature(trial)
                for ch, value in enumerate(values):
                    row[f"{name}_ch{ch+1}"] = value

            rows.append(row)
    return pd.DataFrame(rows)