"""Match date-grouped development folds to the two published archives."""

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from data import OCC, SUP


def development_folds(development):
    dates = np.sort(development["_DATE"].unique())
    splits, records = [], []
    for number, (train_dates, val_dates) in enumerate(
        TimeSeriesSplit(n_splits=5).split(dates), start=1
    ):
        training = development.loc[
            development["_DATE"].isin(dates[train_dates])
        ]
        validation = development.loc[
            development["_DATE"].isin(dates[val_dates])
        ]
        if training["_DATE"].max() >= validation["_DATE"].min():
            raise ValueError(
                "Development folds are not forward chronological."
            )
        records.append(
            {
                "fold": number,
                "train_start": str(training["_DATE"].min()),
                "train_end": str(training["_DATE"].max()),
                "validation_start": str(validation["_DATE"].min()),
                "validation_end": str(validation["_DATE"].max()),
                "training_rows": len(training),
                "normal_training_rows": int(training.LABEL.eq(0).sum()),
                "validation_rows": len(validation),
                "validation_anomalies": int(validation.LABEL.sum()),
            }
        )
        splits.append((training.index, validation.index))
    table = pd.DataFrame(records)
    for root in (OCC, SUP):
        expected = pd.read_csv(root / "results/2019/tables/time_folds.csv")
        pd.testing.assert_frame_equal(table, expected)
    return splits, table
