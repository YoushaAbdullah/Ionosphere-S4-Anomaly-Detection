"""Score alternate proxy targets with the same years and fresh validation freezes."""
import json

import pandas as pd

from evaluate import OUT, ARMS, date_ci, decisions, fit, scores, thresholds


def variant(frame, alternate):
    chosen = frame.copy()
    if alternate == "0.30 proxy":
        chosen["LABEL"] = chosen.s4_proxy.ge(.30).astype(int)
        return chosen
    # Move C/N0 predictors back one minute so the histories end before
    # either constituent proxy window, including its detrending samples.
    keys = ["date", "prn"]
    chosen = chosen.sort_values(keys + ["minute_after_11utc"])
    by_track = chosen.groupby(keys, sort=False)
    same_track_minute = by_track.minute_after_11utc.diff().eq(1)
    earlier_proxy = by_track.s4_proxy.shift()
    features = ARMS["history"][3:]
    chosen[features] = by_track[features].shift()
    chosen["LABEL"] = (chosen.s4_proxy.ge(.20) & earlier_proxy.ge(.20)).astype(int)
    # Require both successive rows and their original quality flags.
    return chosen[same_track_minute].copy()


def main():
    rows = pd.read_csv(OUT / "screening_rows.csv")
    rows["year"] = rows.date.str[:4].astype(int)
    tests, vals, manifest, sample_counts = [], [], {}, []
    for target in ("0.30 proxy", "two consecutive 0.20 minutes"):
        cohorts = {year: variant(rows[rows.year.eq(year)], target) for year in (2022, 2023)}
        train, val = cohorts[2022], cohorts[2023]
        fitted, cutoffs = {}, {}
        for year, cohort in cohorts.items():
            sample_counts.append((target, year, len(cohort), cohort.LABEL.sum(),
                                  cohort.loc[cohort.LABEL.eq(1), "date"].nunique()))
        for arm in ("summary", "history"):
            fitted[arm], _ = fit(arm, train)
            score = scores(arm, fitted[arm], val)
            cutoffs[arm] = thresholds(val.LABEL, score)
            record, _ = decisions(val, score, cutoffs[arm], "2023 validation", arm)
            vals.append(record.assign(Target=target))
        manifest[target] = cutoffs
        (OUT / "alternate_freeze.json").write_text(json.dumps(manifest, indent=2) + "\n")
        test = variant(rows[rows.year.eq(2024)], target)
        sample_counts.append((target, 2024, len(test), test.LABEL.sum(),
                              test.loc[test.LABEL.eq(1), "date"].nunique()))
        for arm, models in fitted.items():
            score = scores(arm, models, test)
            record, _ = decisions(test, score, cutoffs[arm], "2024 test", arm)
            replay = date_ci(test, score, cutoffs[arm])
            tests.append(record.merge(replay, on=["Model", "Threshold_Method"]).assign(Target=target))
    pd.concat(tests).to_csv(OUT / "alternate_test_metrics.csv", index=False)
    pd.concat(vals).to_csv(OUT / "alternate_validation_metrics.csv", index=False)
    pd.DataFrame(sample_counts, columns=["target", "year", "observations", "positives", "positive_dates"]
                 ).to_csv(OUT / "alternate_support.csv", index=False)


if __name__ == "__main__":
    main()
