# Dissertation writing rules derived from FINAL.pdf

## 1. Purpose, source and authority

Use this guide whenever planning, drafting, revising or checking the owner's dissertation. It records the supplied example's complete structural architecture, argument flow, paragraph functions, sentence patterns, visual evidence, technical depth and supporting records. Write original prose for the owner's research. Preserve the example's rhetorical functions rather than substituting S4 nouns into its sentences. Attribute borrowed ideas and methods to their actual sources.

**Reference:** Zehaab Ahmad, *Small Language Models for Healthcare*, COMP702 M.Sc. Project (2025/26), School of Computer Science and Informatics, University of Liverpool; supervisor named in the example: Dr Konstantinos Tsakalidis. These are reference-document details, not the owner's identity, programme or supervisors.

The uploaded `FINAL.pdf` contains 78 physical pages, seven chapters, eight appendices, 115 bookmarked headings, 16 numbered figures, 31 numbered tables and 52 bibliography entries. Its SHA-256 is `7e721b3fcd440c0c0033fe6aa9e4f6a15f019fae6e5145a45343c640c9d20e4d`. The original and verbatim working extract stay in ignored `references/`; do not redistribute them as project-authored material. [source_audit.json](source_audit.json) records reproducible measurements. [SOURCE_HEADING_REGISTER.md](SOURCE_HEADING_REGISTER.md) is an integral part of these rules: it lists every bookmarked heading, including all third-level sections and appendix subsections. Read it as well as this guide; consult [source_outline.json](source_outline.json) for automated checks.

Three kinds of statement must remain distinct:

- **Observed source feature:** what this particular PDF actually contains, with physical PDF page references below.
- **Writing rule:** the reusable function inferred from that feature, such as separating design from implementation or answering each research question explicitly.
- **Project adaptation:** how that function should be fulfilled with the owner's documented S4 evidence. An adaptation is not evidence that the corresponding experiment has already been executed.

Actual university regulations, the approved degree rubric, ethics decisions and supervisor instructions take precedence over inferred formatting conventions. Obtain and cite the applicable institutional template before claiming compliance. The example does not prove its own institutional approval and is not evidence of UMPSA dissertation requirements. Do not copy Liverpool declarations, BCS accreditation claims, course codes, personal acknowledgments, signatures, approval categories or dates.

This is a dissertation guide, separate from the journal manuscript guide. Apply the project's scientific and evidence rules in both documents, but do not impose the journal's abstract length, article layout or section limits on the dissertation. Changes to this guide do not authorize scientific changes, new runs, altered features, labels, thresholds, partitions or archived results.

## 2. Required architecture and depth

### 2.1 Front-to-back order

Retain the following order and chapter functions. Source page references are physical PDF pages; from PDF page 4 onward the printed page normally equals PDF page minus three. Do not copy these numbers into a new document's contents.

| Order | Element | Source PDF pages | Required function |
|---|---|---:|---|
| 1 | Cover | 1 | Identify dissertation, author, programme, supervisor and institution. |
| 2 | Student Declaration | 2 | Use the owner's current institution-approved integrity declaration and genuine signature/date. |
| 3 | Acknowledgments | 3 | Credit actual support in original, personal wording. |
| 4 | Abstract and keywords | 4 | State problem, design, principal results and bounded conclusion. |
| 5 | Statement of Ethical Compliance | 5 | Explain data, participants, approvals, risks and rights status accurately. |
| 6 | Contents | 6–8 | Automatically generated chapter/section/appendix hierarchy. |
| 7 | List of Figures | 9 | All numbered figures and current page references. |
| 8 | List of Tables | 10 | All numbered tables and current page references. |
| 9 | Chapter 1. Introduction | 11–15 | Motivation, gap, hypothesis, aim, objectives, questions, contributions and roadmap. |
| 10 | Chapter 2. Design | 16–23 | Justify studies, controls, evaluation and requirements before implementation detail. |
| 11 | Chapter 3. Implementation | 24–33 | Explain the actual build, reuse, corrections, configuration and deviations. |
| 12 | Chapter 4. Experimental Results | 34–43 | Present auditable measured findings with integrated visuals. |
| 13 | Chapter 5. Analysis and Discussion | 44–53 | Answer RQs, explain findings and qualify interpretation with evidence. |
| 14 | Chapter 6. Conclusion and Future Work | 54–57 | Resolve aim/objectives/RQs and prioritize discriminating future studies. |
| 15 | Chapter 7. BCS Project Criteria and Self Reflection | 58–61 | Map applicable assessment criteria and critically reflect on actual work. Adapt the institutional label. |
| 16 | Bibliography | 62–65 | Supply complete and verified numbered references. |
| 17 | Appendices A–H | 66–78 | Preserve traceability, algorithms, provenance, disclosure and reproducibility records. |

There is **no separate Literature Review chapter** in the example. Integrate literature into Introduction 1.1, design-relevant background in 2.2, and interpretation in Chapter 5. Do not insert a generic literature-survey chapter while claiming to follow the exact example structure. If the actual degree requires one, document that approved structural departure explicitly.

### 2.2 Level of detail and balance

Use the example's density of explanation, not its page count as a quota. Extracted approximate word totals include tables, captions, headings and page numbers, so they are not prose-only targets: Introduction 1,800; Design 3,372; Implementation 3,244; Results 2,828; Discussion 4,649; Conclusion 1,749; Reflection 1,937; appendices 3,502. The substantial discussion is a defining feature. Do not produce a long implementation chapter followed by a superficial discussion.

Preserve all seven chapter roles and the full subsection-function coverage recorded below and in the heading register. Topic-dependent headings must become S4-relevant headings rather than retaining healthcare/model-specific names. Match the detailed treatment of important choices: rationale, implementation, output, diagnostic, limitation and next discriminating test. Never fabricate a failure, analysis, research question, personal experience or result merely to fill a template slot. Mark an unavailable analysis as not performed; distinguish an inapplicable slot from missing evidence.

### 2.3 Central argument

Build the dissertation around a clear question, a testable conditional hypothesis and complementary studies. Show what each comparison holds fixed, varies and cannot identify. A model inventory is not an argument. A numerical advantage is not automatically a causal explanation or novel algorithm.

For the current project, OCC and both-class imbalance learning can serve as two study strands if consistent with approved research questions. Their supervision and fitting budgets differ; explain these differences rather than presenting an algorithm-only controlled comparison. Unlike the example's accuracy-versus-token-F1 studies, both S4 strands may use the same classification metrics on matched observations. Compare those shared metrics when reference definitions, population, partitions and operating points agree; do not import a blanket prohibition on cross-study comparison from the example.

## 3. Front-matter writing rules

### 3.1 Cover, declaration and acknowledgments

The reference cover uses a prominent centred title, thin coloured horizontal rule, large vertical spacing, centred submission block, author identifier, supervisor block and school/university footer. Recreate this hierarchy only where compatible with the owner's official template. Populate verified owner/programme information; leave unknown degree, student number and submission date visibly pending in working drafts. The owner's research-assistant role is not automatically the degree title.

Use the actual declaration supplied by the owner's institution. Do not sign on behalf of the author or state that a policy has been read or approval received without confirmation. Reuse of earlier assessed work requires the applicable institutional process. Distinguish this academic-integrity declaration from ethics and AI disclosures.

The source acknowledgments contain three prose paragraphs: supervisor guidance and its concrete effect; family support; friends/peers. Preserve that grouping only for genuine contributors. Do not copy sentiments, claim conversations or invent support. Funding acknowledgments belong in the required institutional location and must use verified funder/grant wording.

### 3.2 Abstract

The source abstract is a substantial single-page abstract, with four prose paragraphs followed by a keywords line. Its extracted page has roughly 500 words including heading/keywords. This is an observed scope, not a universal word limit. Confirm the degree limit before finalizing.

Use this four-paragraph sequence:

1. **Problem and gap:** establish the real problem, identify why existing comparisons are ambiguous and state the research purpose. End by introducing the complementary studies.
2. **Design:** identify data, study populations, principal models/controls, chronological development and evaluation conditions. Explain what was held fixed and how choices were frozen.
3. **Study A results:** report the decisive metric, numerator/denominator or sample size, meaningful comparator and actual uncertainty/test evidence. Include a material diagnostic if it changes what the apparent advantage means.
4. **Study B results and synthesis:** give the key comparative result and then a bounded cross-study conclusion, followed by decisive qualifications. End with the supported use case or knowledge contribution, not an unsupported deployment promise.

Include precision, recall and F1 alongside counts where these are the decisive S4 results. Distinguish fixed operating-point comparisons from separately selected F1 thresholds. Numerical reporting must agree with the results chapter and archived evidence. Do not invent significance, confidence intervals or a novel architecture. Use present tense for the problem/conclusion and past tense for executed methods/results. The example uses ten semicolon-separated keywords; choose an informative, institution-compliant set rather than copying its clinical terms or treating ten as mandatory.

### 3.3 Ethical compliance

Follow the source's four-part reasoning: data/participant classification and actual use; intended research use and unassessed deployment risks; provenance/redistribution obligations with appendix links; explicit approval-record limits. State whether identifiable information or participants were involved, using actual project records. Public availability alone does not prove a licence or waive ethics review. Do not transfer the source's A0/C0 codes to this project.

For S4 work, distinguish reference-defined detections from independently verified physical scintillation events. Describe intended monitoring relevance without asserting safety-critical GNSS readiness. State which raw data and derived artifacts may be shared, and what remains unverified. Cross-reference Appendices D and H rather than replacing the ethics statement with a vague assertion that everything is open access.

### 3.4 Contents and lists

Use real heading styles, caption fields and automatic cross-references. Include front matter, chapter subsections, bibliography and appendices in the contents according to the actual template. Generate figure/table lists from captions, with consistent numbering and leader dots. Refresh all fields after editing and before PDF export. The source's front-matter contents labels are not a reliable pagination standard: its declaration/acknowledgment entries do not align cleanly with later printed pagination. Correct this class of defect instead of reproducing it.

## 4. Chapter 1 — Introduction

### 4.1 Section 1.1: Context and motivation

Preserve the source's sequence of connected prose and a short factor-definition list:

1. Open with the relevant scientific/operational problem and the common decision heuristic. Explain why the choice matters, supported by high-quality literature.
2. Introduce concrete prior approaches and show which factors their comparisons change together. Use citations to support the precise observation, not a generic claim of rapid progress.
3. Define the factors necessary to understand the research question. A compact bullet list is appropriate when these definitions are genuinely parallel.
4. Synthesize why prior evidence does not answer the specific question. Move from examples to the gap; do not list papers without analysis.
5. Close with the domain-validity boundary: what benchmark success can establish and what it cannot establish.

For S4, connect high-latitude GNSS conditions, rare exceedances, detection/false-alarm trade-offs and temporal reliability. Verify relevant physical claims and distinguish them from model-reference agreement. Avoid manufacturing a universal superiority question that unequal training regimes cannot answer.

### 4.2 Section 1.2: Problem statement and hypothesis

Use a paragraph specifying the unresolved comparison; a clear introduction to the hypothesis; a standalone conditional hypothesis; and a paragraph explaining what the design can and cannot test. State decisive missing comparison cells upfront. The hypothesis must specify population, conditions, comparator and outcome rather than promise that ensembles always work better. Do not quietly rewrite a failed hypothesis after observing test results.

### 4.3 Sections 1.3–1.3.2: Aim, objectives and RQs

Retain the nested headings **Aim** and **Objectives and research questions**. Write one focused aim sentence using a research verb, the comparison and the evidence approach. The example has eight objectives and five RQs: preserve the traceability mechanism and comparable granularity, not arbitrary counts unsupported by the project.

Table 1 must link every objective to a question, specific chapter evidence and honest status. Use stable identifiers O1… and RQ1…. RQs must be answerable with recorded observations. Separate running a released artifact, reproducing its training and independently validating its scientific claim. Explain ambiguous wording immediately after the table. Reconcile statuses with Chapter 6 and Appendix A.

### 4.4 Section 1.4: Approach in brief

Write one paragraph per study, naming data, comparisons and evaluation approach. Follow with a complementarity paragraph that explains shared and distinct variables, metric compatibility and what the joint design adds. Save exhaustive hyperparameters for Chapters 2–3.

### 4.5 Section 1.5: Contributions

The source uses five concrete contribution bullets. Each contribution must name a delivered artifact, controlled comparison, diagnostic, analysis or reproducibility improvement and point to its evidence. Distinguish newly authored methods/code from standard algorithms, reused data and prior trained models. Do not label a collection of established classifiers a new architecture. Negative or inconclusive results can contribute when controls and diagnostics make them informative.

### 4.6 Section 1.6: Outcomes

Give a short numerical preview of the strongest supported outcomes, with denominators and meaningful effects where available. Follow it with a paragraph explaining the limitations that change the claim and linking to the discussion. The preview must not be stronger than the results chapter. Distinguish a numerical winner from statistically supported superiority.

### 4.7 Section 1.7: Dissertation structure

Describe Chapters 2–7 by their argument roles. Mention bibliography and supporting appendices when useful. Do not repeat the model list or use a roadmap as a substitute for an introduction's conclusion.

## 5. Chapter 2 — Design

### 5.1 Section 2.1: Research design and positioning

Explain why two studies answer the central question better than one. Place Figure 1 here: show data, controlled comparisons, outcomes, shared conditions and missing comparison cells. Interpret the diagram in prose. Name observational versus controlled elements accurately. Define adaptation/supervision terms relative to the task, not as intrinsic properties of a model.

### 5.2 Sections 2.2–2.2.4: Technical background relevant to design

Preserve four focused background functions: disentangle the factors being compared; explain the adaptation/learning mechanism; describe the primary model family's output architecture; explain the ensemble/selection mechanism and its controls. Replace the source's parameter-efficient tuning, BERT QA and process-reward details with the actual OCC and supervised methods.

Every background subsection must end in a design consequence: a comparator, constraint, hypothesized behavior or validity issue. Explain mathematical notation before use. Cite original algorithmic work and relevant empirical research; avoid a textbook chapter unrelated to the experiments. Name assumptions and mechanisms without treating them as explanations already proven by results.

### 5.3 Sections 2.3–2.3.4: Study A design

Retain four functions:

- **Data, sampling and scope:** source/version, inclusion/exclusion, retained counts, dates, unit of analysis and representativeness. A deterministic prefix is reproducible but not a random representative sample.
- **Controlled comparison:** configuration inventory and factor-status-consequence table. State exactly what is fixed, approximately fixed, intentionally varied and unintentionally different.
- **Ensemble/selection control:** isolate the added component where possible. In the example, majority voting and PRM use the same eight candidates. For S4, identify a legitimate shared-prediction/base-model control without pretending that an unexecuted ablation exists.
- **Additional released-artifact or diagnostic analysis:** distinguish secondary evidence from the principal prediction experiment, including provenance and scope. If no analogous artifact exists, use a documented diagnostic or mark the slot inapplicable rather than inventing one.

Document the scientific reason for every configuration choice, including seed, sample cap, split count, score aggregation, feature-selection scope and threshold policy. A compute constraint is a practical rationale; explain its scientific consequence separately. Do not invent optimality evidence for inherited defaults.

### 5.4 Sections 2.4–2.4.3: Study B design

Retain **Task definition and metrics**, **Comparator ladder**, and **Split strategy and known exposure** functions. Define the prediction unit and reference labels; inventory every comparator's supervision, sample budget and role. Include a simple reference/baseline where justified and actually evaluated. Preserve frozen split identity when using archived trained models; redrawing partitions does not validate old weights.

Show chronological development, five approved time-series folds, validation selection and final evaluation explicitly. Do not replace the approved time-series protocol with random stratification because the example uses it. Record date ranges, fold membership and the status of historical versus separate-year evaluation. Identifier-disjoint observations can still share temporal, spatial, receiver or source context.

### 5.5 Section 2.5: Evaluation and statistical design

Define the primary selection metric and all secondary metrics before discussing winners. For S4, report accuracy, precision, recall, F1, confusion-matrix counts and appropriate imbalanced-data metrics supported by the pipeline; define PR-AUC/AP convention and operating point. Show positive prevalence, sample size and zero-denominator handling. Distinguish macro, weighted and positive-class scores.

Describe validation-only threshold selection, frozen application to tests, tie rules and the exact comparison population. State the unit of uncertainty and what variability it covers. The example's item-level paired tests, Wilson intervals and bootstrap analyses are suitable only under their assumptions; temporal S4 dependence requires an appropriate paired/block or cluster approach if uncertainty is estimated. Do not fabricate these analyses or change the protocol merely to satisfy this guide.

Report non-significant comparisons as inconclusive at the observed precision; do not claim equality. Distinguish planned power analysis from post hoc detectable-effect diagnostics. Never report a hypothesis-test probability as `p = 0`; use an adequately bounded or scientific-notation value. Legitimate zero error rates or zero recall must remain zero when observed.

### 5.6 Section 2.6: Requirements and traceability

Use ER identifiers with requirement/evidence rows. Cover correct data/ref definitions, split isolation, fitting scope, control fairness, threshold freezing, metric computation, uncertainty if performed, reproducibility and rights. A requirement is discharged by a concrete artifact/check, not by saying the pipeline ran. Include requirements not yet satisfied with an explicit pending status.

### 5.7 Section 2.7: Ethical, privacy and safety design

Provide a risk register with why each risk applies, control and residual exposure. Adapt clinical safety to the actual GNSS research context. Include provenance/licensing and overinterpretation of detections where applicable. Formal approval and practical risk controls are distinct; document both honestly.

### 5.8 Section 2.8: Trade-offs and artifact reuse

Justify breadth versus depth, feasible compute, reuse and missing comparator choices. State how each choice limits the inference. Record the identity and permission status of reused artifacts and the distinction between their original creation and current evaluation. Do not imply that reuse means rerunning original training.

## 6. Chapter 3 — Implementation

### 6.1 Chapter opening and section 3.1

Begin with an execution-status map: what was newly implemented, newly run, reused, reloaded, repaired, recomputed or not assessed. Then describe the actual environment and reproduction workflow. Record source commit, data/checkpoint versions and hashes, Python/package versions, OS, hardware, precision, seeds, command, runtime and output locations when available. Missing historical fields remain missing.

Explain persisted intermediate artifacts and deterministic reloads. Record what successful execution proves and what scientific assertions require separate checks. Do not report an old model's training device/time as measured on the current evaluation machine. State unportable paths and undocumented dependency gaps rather than silently claiming perfect reproducibility.

### 6.2 Sections 3.2–3.2.2: Loading and inference

Describe model/checkpoint/config verification, inference inputs and output conversion. Preserve the source's explicit **corrected assumption** subsection: discuss a genuine mistaken assumption only if documented, the evidence that corrected it and its consequence. Do not infer architecture solely from parameter count or a model's name.

State feature order, transformations, fitted-state scope, score direction and prediction schema for the actual S4 models. Retain warnings relevant to missing weights, adapters, feature alignment or fallback behavior. A load call that completes is not proof that intended weights/configuration were used. Count and expose failures rather than converting them silently to apparently valid predictions.

### 6.3 Section 3.3: Paired comparisons

Explain stable observation identifiers, ordering and alignment assertions. Pair predictions on the same rows before differences or paired inference. Document excluded/missing predictions and their effect on the evaluation population. Do not use independent-sample inference for a paired comparison.

### 6.4 Section 3.4: Ensemble and selection implementation

Specify member predictions, aggregation, normalization, member weights, tie-breaking, missing-score handling and threshold conversion. If several procedures share candidate predictions, persist and reuse those exact predictions. Separate selector effects from candidate-generation effects. Explain actual memory scheduling, caching and reload decisions without claiming cross-hardware efficiency from one run.

### 6.5 Sections 3.5–3.5.2: Dataset construction and attempts

Retain nested **Corpus/data source** and **Alternative construction/preparation designs** functions. Inventory raw files and units, then explain validation, exclusion and retained observations. Show a figure separating distinct development branches from a true sequential attrition funnel. Counts must reconcile within the actual branch.

The example narrates three attempts: keyword-answer construction with semantic weakness, long-context generation with span failure, then focused-window generation with verification and cleaning. These are healthcare-specific observations, not tasks to repeat for S4. Record the S4 pipeline's real preparation history and failure modes; mark documentary counts versus recomputed counts. Do not rerun or alter approved pre-EDA preparation merely to match a source example.

### 6.6 Section 3.6: Reused artifacts, splits and defects

Explain frozen split files and archived artifacts, their compatibility checks, and any actual serialization or restoration repair. The example's `None` to `[0,0]` offset defect illustrates a silent semantic change: identify analogous issues only if found, add precise validation and distinguish a repaired state from the original archived evidence. Never claim an unresolved provenance discrepancy was reconciled by guessing.

### 6.7 Section 3.7: Training and post-processing

Include a full configuration table with rationale: model parameters, seed, training population, sample limit, preprocessing, imbalance strategy, search space, stopping rules if applicable, objective, aggregation and validation threshold. Differentiate config defaults, selected values and measured outcomes. For each model explain architecture and learning mechanism at sufficient depth for the reader to reconstruct the training process.

Explain fitting scope and all post-processing: probability/score conventions, threshold relation, fallback/tie logic and exported records. Freeze validation choices before final evaluation. Do not use a test F1 maximum as a deployable threshold or switch the ranking criterion after looking at results.

### 6.8 Section 3.8: Baseline harness

Explain shared evaluation interfaces and any necessary model-specific preprocessing. Fairness means comparable task/population and transparent information budgets, not blindly forcing incompatible models through identical internals. Include simple controls and report unsuccessful baselines rather than hiding them.

### 6.9 Section 3.9: Error analysis

Define an exhaustive, mutually exclusive taxonomy when categories are intended to sum to the full test set; otherwise explicitly allow overlap and report denominators. Separate false negatives, false positives, invalid outputs and subgroup patterns. Define categories before interpreting them. Annotate representative cases with identifiers, time context, reference and prediction. Without independent adjudication, do not equate apparent reference disagreements with confirmed physical/model errors.

### 6.10 Section 3.10: Problems and changes

For each genuine problem write **symptom → diagnosis/evidence → change → verification → consequence for interpretation**. Include unresolved defects. A successful workaround does not erase its effect on comparability. Do not fill this section with invented debugging stories or unverified claims that all errors were resolved.

### 6.11 Section 3.11: Proposal versus implementation

Use a visual scope-change map and table **Original plan / Final implementation / Reason / Effect on evidence**. Distinguish dropped, blocked, deferred, reused, implemented and evaluated items. Discuss consequences instead of merely listing departures. Link to Appendix A's status ledger; the proposal proves intention, not execution.

## 7. Chapter 4 — Experimental Results

### 7.1 Chapter opening and 4.1 run summary

State that this chapter reports measured findings and that Chapter 5 interprets mechanisms and validity. Identify run IDs, exact data periods, model-selection state, output artifacts and executed/unexecuted conditions. Separate stage timings from model loading, historical training and unmeasured intervals; do not infer normalized compute efficiency from wall-clock time on one machine.

### 7.2 Sections 4.2–4.4: Study A result sequence

Preserve the progression **primary controlled comparison → ensemble/selection comparison with a matched control → secondary artifact/diagnostic analysis**. Each subsection must specify population and operating point, show a readable visual/table, state the decisive numeric contrast and give the diagnostic necessary to interpret it.

Include base models and failures, not just the winner. Where available, show paired agreement/disagreement counts, effect and uncertainty. Distinguish values saved by the original notebook from values subsequently derived from those saved outputs. A null comparison with limited discordant cases is not evidence of no benefit. Secondary diagnostics must not be promoted to an independent task-validity claim.

### 7.3 Sections 4.5–4.9: Study B result sequence

Retain these five functions:

1. **Dataset verification and splits:** independently checked retained totals, prevalence, counts by partition and known overlap. Original build logs and current re-verification have different status.
2. **Primary model results:** training/validation diagnostics where meaningful, validation-only threshold selection, then final metrics. A short training curve or single fit does not prove convergence or stability.
3. **Comparator ladder:** all models on matched populations, with class-specific behavior, meaningful uncertainty if computed and explicit information-budget differences.
4. **Error analysis:** taxonomy counts, representative cases and subgroup/time-period results with denominators.
5. **Generalization/exposure analysis:** distinguish historical holdout, genuinely external observations and shared context; explain limitations of any overlap comparison.

A source subgroup's small-sample flag such as `n < 20` is an example convention, not a universal significance or stability threshold. A non-significant overlap comparison does not prove the absence of leakage or temporal dependence. A parameter-count-versus-performance plot is descriptive, not a scaling law or efficiency benchmark.

### 7.4 Section 4.10: Cross-study summary

Synthesize the findings without averaging incompatible endpoints or conflating different supervision budgets. The source separates its unlike metrics into different axes. For S4, use common F1/precision/recall plots where legitimately comparable, with clear dataset/threshold labels. Explain the joint answer and carry unresolved comparisons forward to Chapter 5.

### 7.5 Numerical and selection requirements for this project

- Rank the primary model comparison by the approved **positive-class F1 criterion**. Development selection and test reporting are different operations. Do not select/re-tune a production winner on the final test; a descriptive test ranking must be labelled as such.
- Report **accuracy, precision, recall, F1 and TN/FP/FN/TP** for every principal model and evaluated operating point. Add balanced accuracy, specificity, MCC, ROC-AUC, PR metrics and false-alarm burden where actually computed and meaningful. Define each measure and averaging convention.
- Show counts alongside rates so rare-event results remain interpretable. State rounding and score scale; do not mix percentages with 0–1 scores. Recompute from integer confusion counts for consistency checks when available.
- Never mix a model's F1-selected threshold with another model's fixed-FPR threshold in one unqualified ranking. Label thresholds and their selection periods in table headings/captions.
- Keep 2019's final period described as a previously evaluated historical benchmark. Any separate-year claim requires its actual freeze/execution/evidence record; this guide does not certify a run merely because a prior chat described it.
- Do not silently replace archived values. Report an audit correction with its cause, affected artifacts and provenance.

## 8. Chapter 5 — Analysis and Discussion

### 8.1 Sections 5.1–5.5: RQ-led argument

Keep one principal discussion section per RQ, with meaningful subheadings where a question has distinct confounders. The reference uses five RQs; map to the approved S4 questions without inventing completed analyses. For each use this paragraph sequence:

1. **Answer first:** state supported, supported with qualifications, direction supported/magnitude unresolved, inconclusive or not assessed.
2. **Evidence:** cite the exact table/figure, population, metric, contrast and uncertainty that justify the answer.
3. **Interpretation:** connect algorithm architecture and learning mechanism to the observed pattern, then examine competing explanations and controls.
4. **Scope:** explain exactly which claim survives and which stronger claim the design cannot establish.
5. **Discriminating next test:** specify what evidence would separate alternatives; do not write it as already completed.

Preserve the source's five analytical roles when applicable: released-artifact behavior; incremental value of added selection/complexity; controlled comparison at similar scale; best-performing adapted method versus a comparator ladder; resource efficiency. For S4, use corresponding questions about normal-only versus both-class learning, ensemble benefit, temporal transfer and false-alarm burden only where approved and supported.

### 8.2 Explaining the top F1 models

Discuss the leading reliable models in the main text with the relevant result tables and figures, not an appendix-only ranking. Start with the measured difference and how FP/FN balance creates the F1 result. Explain each architecture sufficiently to make the comparison intelligible: how trees are trained, class balancing or weighting, boosting versus bagging, score aggregation and thresholding, as applicable to the implemented models.

Tie each proposed mechanism to evidence. A training design that increases minority exposure may plausibly improve recall; the result does not by itself prove that balancing caused the improvement. A control/ablation is needed to isolate that causal effect. Distinguish explanations supported by actual subgroup/error patterns from literature-informed hypotheses.

Separate high point-estimate F1 from **reliability**. Use the actual external-period performance, false positives, missed positives, stability evidence and uncertainty to support reliability language. If these checks are absent, say that reliability beyond the measured setting remains unassessed. Do not imply that a high score alone establishes physical event validity or operational readiness.

### 8.3 Confounding and missing comparisons

The source separates architecture/adaptation confounding, label-provenance asymmetry and the missing comparator into nested subsections 5.4.1–5.4.3. Preserve this habit of separating different threats rather than combining them into a generic caveat. Use the actual S4 design's relevant threats.

Explain diagnostic failures that inflate apparent model gaps, possible reference ambiguity, different training information and missing matched controls. Bound direction and magnitude separately when justified by sensitivity analysis; do not invent such an analysis. Failure to detect an improvement is not a demonstrated negative effect. An unresolved loading warning invalidates strong attribution to the intended component until checked.

### 8.4 Resource-efficiency discussion

Distinguish model size, sample budget, inference cost, development cost, hardware/runtime and energy. Include data construction and historical/pretraining cost if the claim requires it and it can be measured. Do not compare an unverified published GPU-hour number with local elapsed time or invent F1-per-minute rankings. Mark resource-efficiency RQs inconclusive if normalized evidence was not collected.

### 8.5 Section 5.6: Joint interpretation

Begin with a clear positive result the studies actually support. Follow with a conditional synthesis specifying population, task, reference, training regime and tested alternatives. Explain why each qualifier matters. Do not turn the conclusion into a list of caveats, and do not imply that unequal training regimes isolate an algorithmic effect.

### 8.6 Section 5.7: Original contribution

Name the original experimental design, analysis, control, failure audit, reusable artifact or evaluation protocol. Identify established algorithms and reused data explicitly. Relate each contribution back to Section 1.5 and its evidence. Novelty and citation potential cannot be guaranteed; verify related work before claiming priority or “first”.

### 8.7 Section 5.8: Threats to validity

Use the long validity matrix in the main discussion, with category, limitation, affected claim, bias direction, interpretive consequence and mitigation/future study. Cover internal, construct, dataset, statistical, external and reproducibility validity, plus domain-use and compliance risks where applicable. State unknown bias as unknown. Do not assume a threat always favors the winning method.

Repeat a qualification near a claim only when needed to prevent misinterpretation; consolidate its full evidence and remedy in the matrix. Do not substitute generic boilerplate for a specific mechanism and affected conclusion.

### 8.8 Section 5.9: Reproducibility evidence

Use a criterion/status/evidence-gap balance sheet with Yes/No/Partly, including split identity, versions, predictions, metrics, warning logs, source rights and missing provenance. Saved notebook outputs are evidence of a recorded execution, not proof of an independently repeated run. Recomputed metrics are not the same as retrained models. Separate successful software execution from scientific validity.

### 8.9 Section 5.10: Ethics and application implications

Discuss domain-appropriate risks, permissible use, public-data privacy and rights. The sample's clinical section must become an S4/GNSS research-implications section. State the evidence needed for deployment or independent physical interpretation without asserting it has been obtained. Keep actual ethical approval status consistent with the front matter.

## 9. Chapter 6 — Conclusion and Future Work

### 9.1 Section 6.1: Conclusion

Follow the source's approximately six-paragraph reasoning pattern, adjusting length to evidence:

1. Restate the problem and complementary-study design without restarting the literature review.
2. State the central supported conditional conclusion.
3. Explain the important negative, inconclusive or diagnostic finding that limits a simple success story.
4. State the practical engineering/data lesson, connected to the observed evidence.
5. Give the intended reader a narrow, actionable scientific interpretation.
6. End with the domain/application boundary and overall knowledge contribution.

Do not introduce new experiments, previously unseen numbers, citations essential to a new argument or unreported claims in the conclusion. Avoid claiming general superiority from the best model on one period.

### 9.2 Sections 6.2–6.4: Answers, completion and limitations

Include an RQ answer table with answer, rating and principal qualification. Reconcile every answer with Chapter 5. State achievement of aim and each objective using the Section 1.3 identifiers; clarify reused versus newly completed work and dropped/deferred objectives. Then summarize only the decisive limitations and link to their fuller treatment. Do not conceal an unanswered question by silently removing it.

### 9.3 Sections 6.5–6.5.9: Prioritized future work

The source has nine numbered priorities: matched adaptation of the missing comparator; repeated seeds; grouped re-partitioning; expert adjudication; alternative prompting; broader evaluation; selector sensitivity; normalized compute/energy measurement; provenance reconciliation. Retain their **evidence-strengthening functions**, not their healthcare implementations or an arbitrary promise of nine S4 experiments.

For every priority give **Limitation addressed → Method → Expected benefit → Measurable success criterion**. Put tests that could change the central conclusion before convenience improvements or interfaces. For this project, independently validated events, approved new-period transfer, temporal dependence, matched budgets, threshold stability and provenance may be relevant only as justified by the actual gaps. Mark all future studies as proposed and obtain approval before scientific changes/execution outside current authorization.

## 10. Chapter 7 — Assessment criteria and critical reflection

### 10.1 Section 7.1: Criteria-to-evidence map

Preserve a final chapter that maps required assessment criteria to specific work and then critically evaluates the author's process. The source's six BCS criteria concern systematic understanding; techniques; originality in applying knowledge; critical evaluation of complex issues; self-direction/professional problem solving; and self-evaluation. These describe the example, not confirmed requirements for this degree. Use the actual approved rubric; until known, label the mapping provisional and the BCS title source-specific.

Each row needs Criterion / Demonstrated by / Specific evidence. Cite chapters, algorithms, artifacts or documented decisions. A vague claim of working hard is not evidence of a criterion.

### 10.2 Sections 7.2–7.2.6: Reflection

Use first person only for authentic author decisions and learning. Preserve all six reflective functions:

- **What I did well:** concrete decision, evidence and why it improved the work.
- **What I did poorly:** planning weakness, consequence and a better alternative.
- **Technical mistakes and incorrect assumptions:** genuine mistaken inference, correction and remaining issue.
- **Skills developed:** specific technical, statistical and engineering skills with examples.
- **Project management, communication and time management:** scope changes, dependencies, supervision and scheduling based on actual experience.
- **Experimental-software learning:** explain how running code differs from answering a valid research question and what would change if restarting.

The source's lessons include early baseline smoke tests, metadata inspection, split design before training, uncertainty limits and provenance from day one. Use these as planning principles, not invented claims that the owner personally made the source author's mistakes. Ask for author input where personal experience is unknown. Do not invent supervisor conversations, emotional responses or independent authorship of AI-assisted work.

## 11. Sentence, paragraph and academic style

### 11.1 Sentence architecture

Match the example's analytical grammar with original language. Use these abstract patterns as compositional templates, not fixed sentences to repeat:

| Function | Original placeholder pattern | Check |
|---|---|---|
| Define the problem | `[Observed practice] leaves [specific comparison] unresolved because [jointly varying factors].` | Are practice and gap supported? |
| State design | `To examine [RQ], [study] compared [conditions] while holding [controls] fixed.` | Were those controls actually fixed? |
| Explain a choice | `[Configuration] was selected to [scientific purpose]; [practical constraint] limited [scope].` | Separate empirical support from convenience/default. |
| Report a result | `On [population], [model] obtained [metric/value], compared with [comparator/value] at [operating point].` | Same denominator, metric and threshold policy? |
| Explain a mechanism | `[Mechanism] is consistent with [observed pattern], although [alternative] was not isolated.` | Do not imply an unperformed ablation. |
| Bound a claim | `[Evidence] supports [narrow conclusion] under [conditions]; [broader claim] requires [missing comparison].` | Specific missing evidence, not generic caution. |
| Interpret a null | `[Contrast] was unresolved at [precision/sample], so [equivalence claim] is not established.` | No invented power/uncertainty. |
| Admit a defect | `[Diagnostic] exposed [problem]; [change] corrected [part], while [remaining issue] persists.` | Did verification actually occur? |
| State future work | `[Proposed test] would address [threat] by [method], assessed using [criterion].` | Clearly future, measurable and approved before execution. |

Use varied sentence lengths, explicit subjects and precise verbs. Introduce comparisons before dense numerical clauses. Prefer one principal inferential claim per sentence. Use technical names when they distinguish mechanisms. Avoid promotional terms such as revolutionary, flawless, unprecedented or state of the art unless the defined evidence supports them. Do not copy the source's unusual phrasing, punctuation mistakes or sentence-level expression.

### 11.2 Paragraph architecture and flow

A substantive paragraph should normally contain **topic/answer → evidence or technical explanation → interpretation → qualification or transition**. Some short result paragraphs need only the first three moves; do not force every paragraph to end with a caveat. Each paragraph develops one job and hands off to the next. Use multi-paragraph subsections for genuinely different mechanisms or threats.

Typical paragraph roles by location: introduction moves from importance to gap; design from decision to rationale/control; implementation from operation to verification; results from measured contrast to diagnostic; discussion from RQ answer to explanation and scope; conclusion from synthesis to implication; reflection from action to learning. Do not turn these into disconnected bullet summaries. Use lists for parallel objectives, criteria, risks, future priorities and reproducible procedures.

The source has compact, often substantial prose paragraphs, not a uniform sentence count. PDF line/block boundaries do not establish exact Word paragraph lengths. Match functional density rather than imposing fabricated numeric limits. Use active voice for author actions, measured past tense for executed procedures, present tense for established definitions and supported conclusions, and conditional/future tense for proposed work.

### 11.3 Terminology and claim discipline

Define an acronym at first substantive use, then use it consistently. Keep Study A/B labels stable or provide an explicit OCC/supervised mapping. Maintain consistent spelling, model names, metric capitalization and sample-unit terminology. Distinguish normal-only training, both-class training, development validation, historical holdout and external evaluation.

Use explicit evidence-status vocabulary: planned, executed, reused, reverified, recomputed, documentary, unavailable, unresolved, not assessed, not implemented and proposed. These are not interchangeable. Preserve a confident positive conclusion when supported, alongside the exact boundary. Avoid both unsupported causal language and indiscriminate hedging.

## 12. Figures: complete role catalog and placement rules

The source contains the following 16 figures. Keep their explanatory functions and comparable visual depth. Exact chart count is subordinate to actual evidence: never invent a training curve or analysis to fill a slot. A not-applicable role requires an explicit coverage note. Main findings and comparisons belong in the chapter text; the runtime record can remain supporting material as in the source.

| Source figure | PDF page | Source role | S4-equivalent function |
|---|---:|---|---|
| 1 | 16 | Overall research design | Two-study evidence map, shared conditions and missing controls. |
| 2 | 25 | Study A implementation pipeline | OCC fit/score/ensemble/threshold/export workflow. |
| 3 | 27 | Three dataset designs and attrition | Actual preparation branches, validation and retained counts. |
| 4 | 29 | Study B construction/adaptation/evaluation pipeline | Both-class pipeline with fitting and evaluation isolation. |
| 5 | 32 | Proposal to final implementation | Approved scope changes and their consequences. |
| 6 | 34 | Approximately constant-scale Study A accuracy | Actual controlled base/OCC contrast; use appropriate S4 metrics. |
| 7 | 36 | Shared-candidate inference-time selection | Actual ensemble versus matched base/selection comparison. |
| 8 | 37 | Released trajectory/soft-label analysis | Documented secondary diagnostic, if one exists. |
| 9 | 38 | Dataset composition and frozen splits | Dates, prevalence, retained counts and chronological fold/test map. |
| 10 | 39 | Fine-tuning training/validation loss | Learning/fit diagnostic only if produced and meaningful. |
| 11 | 39 | Validation-only threshold selection | Development metric/operating-point curve with frozen choice marked. |
| 12 | 40 | Parameter count versus token F1 | Relevant complexity/performance diagnostic, without efficiency overclaim. |
| 13 | 41 | Error taxonomy and topic performance | FP/FN distribution and subgroup/date performance with counts. |
| 14 | 42 | Held-out performance by context overlap | Temporal/domain-exposure or separate-period diagnostic actually evaluated. |
| 15 | 43 | Cross-study synthesis | Matched-population F1/precision/recall and alarm burden comparison. |
| 16 | 67 | Recorded stage runtimes | Appendix B stage timings, hardware, exclusions and missing intervals. |

Introduce each figure before placement and interpret it afterward. Use a caption below the figure, a descriptive title, clear units/axes, defined abbreviations, sample size/population, operating point and uncertainty definition when applicable. Captions must distinguish a conceptual diagram from executed measurements. Attribute adapted illustrations and check rights. Prefer editable/vector originals and retain the data/script used to render analytical charts.

Use stable colors across figures for study/model/partition identity. Add labels, shapes or line styles so color alone does not carry meaning. In flowcharts distinguish input, fitting, validation selection, test-only operations, outputs and unavailable conditions. In attrition plots distinguish alternate branches from sequential exclusion. Avoid 3D effects, truncated bar axes that exaggerate gains and chart titles stronger than the measured claim. Multi-panel charts need panel labels and readable legends. Do not show row-bootstrap intervals as temporal uncertainty.

## 13. Tables: all 31 roles and required schemas

Retain the source's balance of main-text result tables and supporting audit tables. Tables 1–22 belong to the corresponding chapters, 23–31 to the appendices. Topic-specific count/parameter columns may change, but their evidential purpose must remain visible. Use caption above table, units/scale in headings, short cells and notes defining abbreviations and missing values.

| Source table | PDF page(s) | Role and required schema/function |
|---|---:|---|
| 1 | 13 | Objective traceability: ID / Objective / RQ / Evidence in dissertation / Status. |
| 2 | 18–19 | Study A configuration: Setting / Value; add scientific rationale and provenance for S4. |
| 3 | 19 | Controls: Factor / Status / Consequence. |
| 4 | 20 | Comparator inventory: Model / Size or complexity / Prior training / Target-task adaptation or supervision / Role. |
| 5 | 22 | Requirements: ID / Requirement / Evidence; show pending status where necessary. |
| 6 | 22–23 | Risks: Risk / Why applicable / Control / Residual exposure. |
| 7 | 28 | Preparation iterations: Attempt / Method / Output / Failure / Design response; counts tagged by evidence status. |
| 8 | 29–30 | Training/post-processing: Hyperparameter / Value; add rationale, fitting scope and selection source. |
| 9 | 32–33 | Scope change: Original plan / Final implementation / Reason / Effect on evidence. |
| 10 | 35 | Study A primary performance: population, conditions, denominators, metrics and diagnostics. |
| 11 | 36 | Shared-control ensemble/selector comparison: method, counts, score and matched contrast. |
| 12 | 37 | Secondary artifact/diagnostic quantities, with definition and provenance. |
| 13 | 38 | Dataset totals, classes, partitions and known exposure/overlap. |
| 14 | 39 | Primary model validation/test results, thresholds and class-specific behavior separated. |
| 15 | 40 | All comparator final-test results on the same declared population. |
| 16 | 40–41 | Statistical evidence: Comparison / Effect / Interval or actual test / Interpretation; unavailable means not assessed. |
| 17 | 41 | Error taxonomy: Category / Definition / Count / Percentage with denominator. |
| 18 | 42 | Generalization/exposure: Group / n / relevant score / uncertainty if computed / valid interpretation. |
| 19 | 49–51 | Validity: Category / Limitation / Affected claim / Direction of bias / Interpretive consequence / Mitigation or future experiment. |
| 20 | 52 | Reproducibility: Criterion / Status (Yes, No, Partly) / Evidence or gap. |
| 21 | 55 | Final RQ answers: RQ / Answer / Rating / Principal qualification. |
| 22 | 58 | Applicable degree criteria: Criterion / Demonstrated by / Specific evidence. |
| 23 | 66 | Proposal status ledger: Proposed element / Final status / Consequence. |
| 24 | 67 | Recorded environment/run configuration: Item / Recorded value, including missing fields explicitly. |
| 25 | 67–68 | Full subgroup/topic results: Group / n / score(s) / interpretability note. |
| 26 | 72–73 | Evidence map: Dissertation location / Claim / Notebook cells or source identifiers / Recorded evidence / Status / Limit. |
| 27 | 74–75 | Cross-cutting gaps: Limitation / Evidence and status / Affected finding / Interpretation constraint / Mitigation in dissertation / Required action. |
| 28 | 76 | Corpus/data provenance: Source as recorded / Issuing body / Version/date / Role / Rights and terms / Verification status. |
| 29 | 77 | Third-party artifacts: Artifact / Role / Licence label / Verification notes and upstream dependencies. |
| 30 | 78 | Reproducibility snapshot: Item / Recorded value / Verification. |
| 31 | 78 | Redistribution: Artifact type / Permission status / Consequence. |

For S4 result tables include TN, FP, FN, TP, accuracy, precision, recall and F1 in readable layouts; use companion tables/panels rather than compressing dozens of columns into unreadable text. Include dataset/year, date range, positive count, threshold policy and selection basis. Add other computed metrics without overwhelming the primary comparison. Sort the main model comparison by the approved F1 rule and **bold the relevant best F1 within a comparable group**. Mark tied rounded values honestly. Highlight reliable findings in the discussion using the actual reliability evidence; boldface alone is not a reliability assessment.

Repeat header rows across pages, keep a row together where feasible, label continuations and verify text is not clipped. Use consistent decimal precision and explicit NA/not assessed labels. Never leave a blank cell to hide an unfavorable result. For a multi-page matrix, retain the full main-text argument and use appendices for the expanded evidence ledger, not as a place to hide limitations or headline results.

## 14. Equations, notation and reproducible technical exposition

The source uses technical expressions and pseudocode but does not establish a universal numbered-equation style. For the target dissertation, provide the equations needed to understand the actual models, aggregation, thresholding and evaluation. Define symbols, domains, units and assumptions before interpreting them. Give an equation's scientific purpose and explain configuration choices nearby.

Use native editable equation objects in the final Word/Google Docs document where supported; do not insert screenshots of formulas as a substitute. Keep LaTeX/plain-source equivalents in the writing source when useful. Number equations consistently if referenced and use automatic cross-references. Check rendered subscripts, superscripts, Greek letters, inequalities and metric denominators after export. Never invent a theoretical derivation for an empirical choice or copy unrelated QA equations into S4 methods.

## 15. Bibliography and citation practice

The example uses 52 numbered entries in first-citation order, bracketed in-text citations and number ranges. Its bibliography introduces references in order of first use and distinguishes research from model/data/software documentation. Follow this style unless the actual degree prescribes otherwise. The count 52 is descriptive, not a citation quota.

Verify author names, year, title, venue, volume/issue, pages/article identifier and DOI against primary records. Web artifacts require organization/author, version/revision where available, URL and actual access date. Distinguish preprint from final publication. Cite algorithms and dataset sources at their first substantive use and cite the exact evidence supporting each scientific claim. Do not import the example's clinical bibliography into an S4 thesis.

Apply the owner's research-literature quality requirements to scientific evidence. Necessary authoritative dataset, licence, code/model and institutional documents are provenance sources, not substitutes for high-quality scientific papers and not excluded merely because they have no journal quartile. Never invent citation counts, quartiles or verification dates. Re-check literature and journal status when making such claims. A highly cited or Q1 paper is not automatically relevant or methodologically sufficient.

Audit every in-text number against its bibliography entry and every entry for actual use. Keep quotations minimal and attributed. Original paraphrasing requires understanding and citation; sentence imitation with nouns swapped does not satisfy this requirement.

## 16. Appendices A–H: complete supporting evidence rules

### Appendix A — Proposal-to-final scope traceability

Preserve the full status ledger corresponding to Table 23. Cover every material proposed element, final state and consequence. Include deferred and dropped work. This is a completeness/status record; Chapter 3's scope table explains the causal reasons and evidence effects. Keep both consistent without duplicating pages of prose.

### Appendix B — Reproducibility record and supporting detail

Include the recorded environment/configuration table, stage-runtime figure and full subgroup results. Distinguish actual run environment from historical model training, pipeline time from exclusions, and measured fields from unknown ones. Report small subgroup counts openly and avoid unsupported rankings. Keep the headline comparative tables and figures in the main results chapter.

### Appendix C — Key evaluation algorithms

The source has three five-step pseudocode blocks, numbered continuously 1–15: multiple-choice parsing; majority vote/PRM selection; extractive answer selection. Preserve the three concise algorithmic functions and explicit edge cases, not the QA-specific procedures.

For S4, document the actual preparation/reference and chronological partition procedure; fitting/scoring/ensemble procedure; frozen-threshold evaluation and export verification. Include inputs, outputs, fitted-state boundaries, identifiers, tie/fallback rules and invariants. Refer to tested code rather than pretending pseudocode is execution evidence. Continuous step numbering is an observed style choice; use an unambiguous consistent scheme.

### Appendix D — Dataset provenance completion record

List what is known, what is missing and what records would resolve each gap. Include source title/provider, versions/dates, persistent identifiers, licence terms, source counts and dataset derivation. Preserve unresolved discrepancies explicitly. Public availability is not proof of redistribution permission. Do not assert an absent original source ledger has been recovered.

### Appendix E — AI-assistance disclosure

Describe the tools and actual assistance used, human review, verification, responsibility and applicable policy. The reference says AI was used only for writing, not data/experiments/results/RQs. **Do not reuse that statement for this project:** Codex assistance has included research planning, code, execution/audits, visual/evidence preparation and manuscript work where recorded. Verify the actual scope and disclose it truthfully. Do not assert that generated citations, code or numbers were checked unless the checks were performed.

The source uses several explanatory paragraphs followed by a labelled generative-AI disclosure. Preserve a clear full disclosure plus concise formal statement if required by the institution. Do not fabricate tool versions, logs, prompt archives or blanket statements of independent authorship.

### Appendix F — Dissertation-to-notebook evidence map

Map every material empirical claim and visual to a stable artifact. Include chapter/section/table/figure, claim, notebook cell position **and stable cell ID** where available, source/config path, run ID, recorded output, evidence status and limitation. Cell positions are one-based and can shift; IDs alone also need notebook revision identity.

Mark saved output, inspected code, recomputed statistic, newly executed result and unverified documentary count differently. A notebook with executed cells and no saved traceback does not prove every scientific claim. Include source commit and output hashes where captured. Do not infer independently reproduced results from saved outputs alone.

### Appendix G — Limitations matrix

Keep the cross-cutting ledger with the Table 27 schema. It complements the validity argument in Chapter 5 by giving exact evidence and required actions across chapters. Separate mitigation actually applied in the dissertation from future work still required. Keep central limitations visible in the main text. Do not convert recommendations into claimed completed corrections.

### Appendix H — Provenance, licence and reproducibility record

Retain all four subsections:

- **H.1 Corpus/data sources:** source/provider/version/role/rights/verification ledger; identify uncertain labels or counts.
- **H.2 Third-party models and data:** artifact role, exact identity, stated licence, actual terms check and upstream dependencies. A licence label is not a completed legal audit.
- **H.3 Reproducibility snapshot:** software, commits, seeds, hardware, splits, data versions, execution status, warnings and missing values. Successful cells do not prove validity or portability.
- **H.4 Redistribution status by artifact type:** separately assess raw material, extracted text, chunks/features, annotations/references, embeddings if applicable, provenance metadata, trained checkpoints and outputs. A permissive source does not automatically permit every derived artifact; a derived artifact is not automatically prohibited either. State verified permission and conditions, or pending status, rather than guessing.

Do not redistribute the uploaded example or its verbatim extract through the repository. Its structural derivative and source identity are retained for audit; the local original remains ignored.

## 17. Layout and final-document production

The PDF is approximately A4 portrait (595.25 × 842 points). Dominant body text is Calibri 11 pt; sample chapter headings are bold 15 pt, second-level headings bold 12.5 pt, with smaller bold levels and compact table/caption text. Tables frequently use approximately 8–9 pt. Body lines on the inspected Introduction page have about 14.8 pt baseline separation. These are measured observations, not confirmed Word settings or institution mandates.

Inspected body text begins near x = 71 pt and ends around x = 527 pt; chapter titles begin near y = 74 pt. These text bounds are not proof of exact margin, binding allowance, paragraph spacing or line-spacing settings. Do not claim exact margins from PDF coordinates. Use the approved Word template to establish final margins and binding requirements.

The source uses left-aligned chapter/section headings and body text, compact paragraphs separated by spacing, centered lower page numbers, a mostly single-column body, bordered light-header tables and colored explanatory figures. Chapters begin on new pages. Apply real styles, keep headings with following text, avoid orphan headings and verify table/figure legibility at normal viewing/print size. Preserve front-matter hierarchy and consistent caption numbering.

Do not intentionally shrink dense tables to the sample's smallest text when readability suffers. Split panels, simplify cells, repeat headers or use an approved landscape page. Check the final exported PDF for cut-off content, broken glyphs, stale captions, overlapping shapes, empty pages, lost hyperlinks, unreadable legends and inaccessible color use. Automatic fields must be updated after pagination stabilizes.

## 18. Source defects and non-transferable details

Record the template faithfully but do not propagate its weaknesses:

- Front-matter pagination/contents inconsistencies require fresh automatic pagination.
- Some prose contains missing punctuation/run-on constructions or awkward transitions; imitate the analytical function, not these defects.
- Documentary source counts and provenance are unresolved in places; retain the habit of disclosure, not the example's unknown values.
- Model-load warnings and fallback behavior are evidence limits, not acceptable defaults to reproduce silently.
- A source's unverified ethics classification cannot become the owner's approval.
- Liverpool, COMP702 and BCS-specific statements require replacement or explicit provisional status for the owner's degree.
- Clinical-use constraints must become actual S4/GNSS evidence boundaries, not copied healthcare claims.
- The example's AI-writing-only statement is unsuitable for the recorded assistance in this project.
- Source figure/table counts, word budgets and nine future priorities are coverage benchmarks, not reasons to fabricate evidence.
- File metadata, a signed-looking page and a filename of FINAL do not prove examination acceptance, policy compliance or research validity.

## 19. S4 project integration and scientific boundaries

Before writing, read root `AGENTS.md`, the relevant experiment `PROJECT_CONTEXT.md` files, the comparative-manuscript context and the paper-writing rules as routed there. Use actual source/config/archived outputs to verify claims. Do not rely on earlier chat numbers or this guide as proof of final metrics.

Preserve approved preparation through EDA, mandatory features, labels, fitting regimes, normal-fit cap and chronological partitions. OCC remains normal-only; the separate supervised experiment retains both classes as approved. Keep experiment files and outputs in their own canonical directories. The dissertation rules live here and do not replace experiment context.

Describe historical and external tests accurately, including the date when choices were frozen and any previous exposure to results. Repeatedly inspected data cannot be made untouched by relabelling it. Distinguish an approved separate-year validation from an unexecuted plan. Reconcile all result counts/metrics against the actual run and compute derived scores transparently.

Explain each configuration scientifically: purpose, source of evidence, alternatives considered, selection data, practical constraint and consequence. If a choice is inherited/default rather than empirically optimized, say so. Do not fabricate a literature justification or retune a frozen method to improve a final score.

Do not introduce scientific changes to fill this dissertation outline. Where an analysis is missing, add a clearly marked evidence gap/proposed study and seek any approval required by the root router. Keep figures/tables embedded in the main narrative at the relevant finding. Use appendices for supporting records, not for hiding the key comparison or its limitations.

## 20. Completion and review gates

### Structure and writing

- [ ] All front-matter elements are present with verified owner/institution details.
- [ ] Seven chapter functions and every source heading function in the register are mapped, adapted or explicitly marked inapplicable with a reason.
- [ ] No generic extra literature chapter has been inserted without documenting a degree requirement.
- [ ] Aim, objectives, RQs, contributions, results, discussion answers and conclusion statuses agree.
- [ ] Paragraphs have coherent rhetorical jobs; original sentences use precise, varied academic language.
- [ ] Personal reflection is based on author-confirmed experience.
- [ ] Future work states methods and success criteria and is clearly not executed work.

### Scientific evidence

- [ ] Every numerical claim has a run/artifact reference and consistent population/threshold.
- [ ] Main comparisons use the approved F1 selection rule; descriptive test rankings are labelled.
- [ ] Accuracy, precision, recall, F1 and confusion counts are consistent; other reported metrics are actually computed.
- [ ] Architecture-based explanations are separated from causal effects established by controls.
- [ ] Historical holdout, frozen external evaluation and proposed new data are distinguished.
- [ ] Dependence, information budgets, uncertainty limits and missing comparisons are described specifically.
- [ ] No result, significance, independent adjudication, execution or reproducibility claim is invented.
- [ ] Configuration choices include scientific rationale and practical/evidence limits.

### Visuals and audit trail

- [ ] All 16 source visual roles and 31 table roles are mapped to actual target evidence or documented as not applicable.
- [ ] Main results, comparative tables and key diagrams are in their relevant chapters.
- [ ] Figure/table captions, units, labels, denominators and uncertainty definitions are complete.
- [ ] Appendix A–H functions and H.1–H.4 are all covered.
- [ ] Evidence maps use stable identifiers/revisions and distinguish saved outputs from reruns.
- [ ] Licences and redistribution permissions are checked per artifact type or explicitly unresolved.
- [ ] AI assistance is disclosed accurately and follows the institution's current policy.

### Production and repository

- [ ] Bibliography entries and in-text citations match and primary metadata is verified.
- [ ] TOC, lists, numbering and cross-references are regenerated after final edits.
- [ ] Equations remain editable and render correctly in the exported document.
- [ ] All pages are visually checked for clipping, small text, orphan headings and broken figures.
- [ ] The official degree template/rubric has been checked; inferred observations are not called institutional requirements.
- [ ] Raw reference PDF/extract remain ignored; no duplicate AGENTS.md/AGENT.md has been created.
- [ ] Archived experimental evidence remains unchanged; Git status and actual checks are reported.

Structural verification of this guide establishes coverage of the example's outline and evidence apparatus. It does not certify a future dissertation's completeness, scientific validity or university acceptance. Perform the same evidence and visual review on the eventual dissertation itself.
