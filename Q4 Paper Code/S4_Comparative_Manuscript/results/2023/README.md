# Frozen external-year evaluation: 2023 archive

The complete archive was scored after fitting **2019 development rows only**.
No 2023 observations entered fitting, feature/model selection or threshold tuning.
The prepared population contains 1,938,690 observations, 924 corrected-S4 reference
positives and 229 observed dates, spanning 2023-01-01 through 2024-01-01.

`tables/external_2023_metrics_all_models.csv` contains 272 metric rows: 65 OCC
candidates and three supervised representatives, each at four unchanged 2019
operating rules. All rows were recomputed from the complete saved score arrays;
see `external_verification.json`. `audit/historical_reproduction.json` checks
whether the refit also reproduces archived 2019 confusion counts.

`source/` preserves the exact executed implementation. The canonical adapter was
subsequently extended to accept the audited public 2019 ZIP in addition to the
original executed ZIP. This is a path/archive-identity compatibility change,
not a refit or a scientific-method change. All 221 usable CSVs are identical.
The execution snapshot retains the original path truthfully.

Full observation metadata, 65 OCC score columns, three supervised score columns
and per-rule detection records remain in ignored `runs/external-2023-01/scores/`.
They are not claimed to be publicly deposited by this archive. Recreate them
using the parent README, or arrange an author-approved durable deposit before
promising their availability in a publication.

Reference positives are observations, not independently verified physical events.
Corrected S4 is retained as an input and defines the >=0.20 reference. OCC and
supervised methods have unequal supervision and sample budgets. The direct-rule
and all-normal controls are in `tables/external_2023_baselines.csv`.
No new model selection, confidence intervals or causal threshold-failure analysis
is implied. Treat these evaluated data as a reproduction benchmark henceforth.
