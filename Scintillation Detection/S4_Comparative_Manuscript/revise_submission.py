"""Insert verified exclusion results into the editable journal manuscript."""

import argparse
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt
import pandas as pd

from data import read_json
from reporting import FAMILIES, RULES, comparison

SHORT = {
    "OCC top-10": "OCC top-10",
    "Balanced random forest": "Balanced RF",
    "EasyEnsemble": "EasyEnsemble",
    "Weighted XGBoost": "XGBoost",
    "Logistic regression": "Logistic",
}
METRICS = ("TP", "FP", "FN", "TN", "Precision", "Recall", "F1", "FPR")


def paragraph(document, prefix):
    matches = [p for p in document.paragraphs if p.text.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one paragraph starting with {prefix!r}.")
    return matches[0]


def rewrite(p, content):
    if p._p.xpath(".//m:oMath"):
        raise ValueError("Refusing to replace text that contains an equation.")
    p.text = content


def add_picture(anchor, path, caption):
    picture = anchor.insert_paragraph_before()
    picture.add_run().add_picture(str(path), width=Inches(6.35))
    anchor.insert_paragraph_before(caption)


def metric_table(document, anchor, rows, caption):
    anchor.insert_paragraph_before(caption)
    table = document.add_table(rows=1, cols=10)
    table.style = "Table Grid"
    headings = (
        "Model",
        "Features",
        "TP",
        "FP",
        "FN",
        "TN",
        "Precision",
        "Recall",
        "F1",
        "FPR",
    )
    for cell, heading in zip(table.rows[0].cells, headings):
        cell.text = heading
    for row in rows.itertuples():
        values = [SHORT[row.Family_label], row.Feature_set]
        values.extend(f"{getattr(row, k):,}" for k in METRICS[:4])
        values.extend(f"{getattr(row, k):.4f}" for k in METRICS[4:7])
        values.append(f"{row.FPR:.3%}")
        for cell, value in zip(table.add_row().cells, values):
            cell.text = value
    for row in table.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                for run in p.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(9)
    anchor._p.addprevious(table._tbl)


def get_results(output):
    if read_json(output / "verification.json")["status"] != "passed":
        raise ValueError("Cannot build a manuscript from unverified results.")
    raw = pd.read_csv(output / "all_metrics.csv", dtype={"Cohort": str})
    no_s4 = raw.loc[
        (raw.Feature_set == "without S4") & (raw.Threshold_Method == "CV_F1")
    ]
    top = no_s4.sort_values(["F1", "Model"], ascending=[False, True])
    best = {
        year: top.loc[top.Cohort == year].iloc[0] for year in ("2019", "2023")
    }
    return comparison(raw), best


def revised_abstract(best):
    r = best["2023"]
    return (
        "Abstract—Amplitude scintillation can disrupt satellite navigation at "
        "high latitudes. For ionospheric monitoring at Skibotn, we examined "
        "whether classifiers screened rare threshold exceedances across years "
        "when the amplitude index that defines the reference was excluded "
        "from their predictors. The prepared 2019 and 2023 archives comprised "
        "1,783,960 and 1,938,690 satellite-level observations. We compared "
        "normal-trained one-class ensembles and supervised ensemble models "
        "against a logistic baseline. The reference was corrected amplitude "
        "scintillation index S4 ≥ 0.20. We used the same five chronological "
        "development folds, froze model and decision settings before "
        "evaluation, and scored both feature sets on the same observations "
        "in each evaluation period. In 2023, the original balanced random "
        "forest with S4 detected all 924 positives with 11 false positives "
        "and no misses at the development F1 threshold (F1 = 0.9941). "
        "The highest observed 2023 F1 without S4 was "
        f"{r.F1:.4f}, with {r.TP:,} detections, {r.FP:,} false positives "
        f"and {r.FN:,} misses. At the separately frozen false-positive-rate "
        "threshold, the original EasyEnsemble produced the fewest false "
        "positives among the three original supervised models. Reporting "
        "both rules and the errors by month and distance from the cutoff "
        "clarifies the limits of retrospective S4 screening at this station."
    )


def revise(source, output, destination):
    document = Document(source)
    document.core_properties.author = (
        "Yousha Abdullah, Razali bin Muda, Kamarul Hawari bin Ghazali"
    )
    selected, best = get_results(output)
    r = best["2023"]
    early = best["2019"]
    rewrite(
        paragraph(document, "Yousha Abdullah¹,"),
        "Yousha Abdullah¹, Razali bin Muda¹*, and "
        "Kamarul Hawari bin Ghazali¹*",
    )
    rewrite(paragraph(document, "3. ME"), "3. METHODS")
    rewrite(paragraph(document, "Abstract—"), revised_abstract(best))

    objective = paragraph(document, "The objectives are to quantify")
    rewrite(
        objective,
        "We quantify the cross-year behavior of classifiers trained with "
        "and without the S4 predictor and examine how decision thresholds "
        "change detections and false alarms. The paired exclusion design "
        "distinguishes agreement afforded by the measured label-defining "
        "index from performance based on the remaining measurements. "
        "The month and distance analyses localize errors within the "
        "evaluated Skibotn archive.",
    )

    rewrite(
        paragraph(document, "We combine two completed workflows"),
        "We compare a normal-trained one-class ensemble workflow adapted "
        "from Tsai and Lin (2021) and both-class supervised ensembles. "
        "The original nine-predictor experiment provides a reference "
        "comparison. The revised experiment retains the same observations "
        "and date folds and excludes S4-derived inputs. Label access, fitting "
        "budgets and model-selection objectives differ across regimes.",
    )
    features = paragraph(document, "The nine predictors are")
    rewrite(
        features,
        "The archived benchmark uses nine predictors: L1 and L2 "
        "carrier-to-noise density, sine and cosine of azimuth, elevation, "
        "mean "
        "carrier divergence, corrected S4, electron content at time of week "
        "and carrier-divergence standard deviation. The exclusion experiment "
        "allows the eight columns other than corrected S4 and forbids other "
        "amplitude-derived predictors. Corrected S4 and the binary label "
        "remain available for evaluation and the direct reference check. "
        "Model fitting uses only the declared predictor columns.",
    )
    dates = paragraph(document, "The separate-year evaluation uses")
    rewrite(
        dates,
        "The separate-year evaluation uses the fixed 2023 archive, with "
        "1,938,690 observations, 924 reference positives and 229 observed "
        "dates from 1 January 2023 to 1 January 2024 in the dataset clock. "
        "Each final model uses only the 2019 development rows. Representation "
        "choices, cluster counts, ensemble memberships and thresholds are "
        "frozen from 2019 development. The preprocessing, feature selectors "
        "and models are then refitted on that development population. "
        "The historical later-2019 and previously evaluated 2023 archives "
        "do not enter fitting or selection for the revised experiment.",
    )
    rewrite(
        paragraph(document, "4.2. Most consistent"),
        "4.2. Archived with-S4 results at the frozen F1 rule",
    )
    rewrite(
        paragraph(document, "4.3. Common false-positive"),
        "4.3. Archived with-S4 results at the frozen FPR rule",
    )
    method = paragraph(document, "3.3. Operating rules")
    method.insert_paragraph_before(
        "The exclusion arm repeats all five development folds using eight "
        "inputs. The normal-only pipeline preserves its 5,000-row fitting "
        "cap and separate score-normalization sample. PCA acts on all eight "
        "inputs. GA permits any nonempty subset, and J48 uses the full "
        "allowlist if no split is found. K-means pseudo-classes and feature "
        "selectors are fitted inside each training fold. Supervised "
        "candidates "
        "retain the full earlier training pool and use pooled average "
        "precision "
        "for family selection, whereas OCC retains its ROC-AUC-based "
        "selection. "
        "A class-weighted logistic baseline uses training-only median "
        "imputation and standardization on the same eight inputs and folds. "
        "F1 and false-positive-rate thresholds are calibrated separately "
        "from pooled out-of-fold scores in the exclusion arm.",
    )
    table_section = paragraph(document, "5. DISCUSSION")
    table_section.insert_paragraph_before(
        "4.6. Predictor exclusion and 2023 error distribution", "Heading 2"
    )
    table_section.insert_paragraph_before(
        "Tables 9–12 compare the archived and revised runs at each separately "
        "frozen operating rule. The best observed exclusion F1 at the F1 rule "
        f"was {early.F1:.4f} in the historical 2019 test ({early.Model}) "
        f"and {r.F1:.4f} in 2023 ({r.Model}, with {r.TP:,} detections, "
        f"{r.FP:,} false positives and {r.FN:,} misses). "
        "These maxima describe the evaluated "
        "outcomes. Model settings and thresholds were selected from 2019 "
        "development before either evaluation period was scored. "
        "The complete supplement identifies the selected configuration per "
        "arm and retains all one-class alternatives and the logistic baseline."
    )
    number = 9
    for rule in RULES:
        for year in ("2019", "2023"):
            rows = selected.loc[
                (selected.Cohort == year) & (selected.Threshold_Method == rule)
            ]
            rows = rows.assign(
                order=rows.Family_label.map(
                    {
                        name: position
                        for position, name in enumerate(FAMILIES.values())
                    }
                )
            ).sort_values(["order", "Feature_set"])
            metric_table(
                document,
                table_section,
                rows,
                f"Table {number}. {year} evaluation at the {rule} rule. "
                "Both feature sets use identical observations.",
            )
            number += 1

    table_section.insert_paragraph_before(
        "We counted false positives and misses by dataset-clock month "
        "and by signed distance from the corrected S4 cutoff. The "
        "supplement gives total observations and reference positives and "
        "negatives for every group. False-positive rates use reference "
        "negatives as the denominator and miss rates use reference positives. "
        "Groups without the relevant reference class have undefined rates."
    )
    errors = pd.read_csv(output / "2023_error_breakdowns.csv")
    best_errors = errors.loc[
        (errors.Model == r.Model)
        & (errors.Feature_set == "without S4")
        & (errors.Threshold_Method == "CV_F1")
    ]
    near = best_errors.loc[
        (best_errors.Breakdown == "signed_s4_distance")
        & best_errors.Group.eq("[0,0.01)")
    ].iloc[0]
    far = best_errors.loc[
        (best_errors.Breakdown == "signed_s4_distance")
        & best_errors.Group.eq("<-0.10")
    ].iloc[0]
    month = best_errors.loc[best_errors.Breakdown == "month"].nlargest(1, "FN")
    worst = month.iloc[0]
    table_section.insert_paragraph_before(
        "The highest-F1 exclusion model missed "
        f"{near.FN:,} of {near.Reference_positives:,} positives within "
        "0.01 above the cutoff. It also raised "
        f"{far.FP:,} false positives among {far.Reference_negatives:,} "
        "observations more than 0.10 below the cutoff. The largest "
        f"monthly miss count was {worst.FN:,} of "
        f"{worst.Reference_positives:,} positives in {worst.Group}. "
        "The errors therefore extended beyond marginal exceedances."
    )
    add_picture(
        table_section,
        output / "figures/month.png",
        "Fig. 8. Monthly 2023 forest errors at both frozen rules.",
    )
    add_picture(
        table_section,
        output / "figures/signed_s4_distance.png",
        "Fig. 9. 2023 forest errors by signed distance from the S4 cutoff.",
    )
    scope = paragraph(document, "5.4. Monitoring")
    forest = selected.loc[
        (selected.Cohort == "2023")
        & (selected.Threshold_Method == "CV_F1")
        & (selected.Family_label == "Balanced random forest")
        & (selected.Feature_set == "without S4")
    ].iloc[0]
    logistic = selected.loc[
        (selected.Cohort == "2023")
        & (selected.Threshold_Method == "CV_F1")
        & (selected.Family_label == "Logistic regression")
    ].iloc[0]
    scope.insert_paragraph_before(
        "At the development F1 rule, the 2023 forest trained without S4 "
        f"recorded F1 {forest.F1:.4f}, with {forest.TP:,} true positives and "
        f"{forest.FP:,} false positives. The logistic baseline recorded "
        f"F1 {logistic.F1:.4f}. The with-S4 forest uses all features eligible "
        "at every split, and the exclusion arm uses the square-root "
        "feature subset. Both settings were chosen on development. These "
        "numbers compare the two development-selected pipelines and cannot "
        "separate the effect of predictor removal from changes in the "
        "selected forest configuration."
    )
    scope.insert_paragraph_before(
        "Prior GNSS studies demonstrate different detection approaches and "
        "measurement resolutions. This study holds the station, reference, "
        "evaluation rows and time order fixed while examining both removal "
        "of the reference-defining predictor and transfer of development "
        "thresholds into a later year. It establishes how these classifiers "
        "agree with a specific Skibotn reference under these conditions. "
        "Independent event labels and multi-station evaluation would address "
        "different questions.",
    )
    conclusion = paragraph(document, "Balanced Random Forest and EasyEnsemble")
    rewrite(
        conclusion,
        "In retrospective Skibotn screening, the archived forest with S4 "
        "achieved F1 0.9941 in 2023 with 924 detections, 11 false positives "
        "and zero misses at its development F1 threshold. Under the same "
        "chronological design, the highest observed F1 among the models "
        f"trained without S4 was {r.F1:.4f} in 2023. EasyEnsemble had the "
        "fewest false positives among the original supervised models at "
        "the separate development false-positive-rate threshold. These "
        "results characterize the value and limitations of the supplied "
        "measurement and operating rules for retrospective screening "
        "at one station against an S4-derived reference.",
    )
    support = paragraph(document, "Complete numerical record")
    rewrite(
        support,
        "The revised supplementary package contains the 2023 runner and "
        "protocol, the exclusion pipeline, the exact frozen settings and "
        "thresholds, all result rows and error denominators, and instructions "
        "for reproducing the two 2019 experiments and the 2023 evaluation. "
        "Reviewers can use the accompanying archive and its manifest.",
    )
    if destination.exists():
        raise FileExistsError(
            f"Choose a new manuscript filename: {destination}"
        )
    document.save(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    args = parser.parse_args()
    revise(args.source, args.results, args.destination)
