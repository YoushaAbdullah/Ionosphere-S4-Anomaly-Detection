## Complete source heading register

This register transcribes all PDF bookmarks. Page numbers identify the supplied PDF, not a required target length.

| Level | Source heading | PDF page | Printed page |
|---|---|---:|---:|
| 1 | Student Declaration | 2 | unnumbered |
| 1 | Acknowledgments | 3 | unnumbered |
| 1 | Abstract | 4 | 1 |
| 1 | Statement of Ethical Compliance | 5 | 2 |
| 1 | Chapter 1. Introduction | 11 | 8 |
| 2 | 1.1 Context and motivation | 11 | 8 |
| 2 | 1.2 Problem statement and hypothesis | 12 | 9 |
| 2 | 1.3 Aim, objectives and research questions | 12 | 9 |
| 3 | 1.3.1 Aim | 12 | 9 |
| 3 | 1.3.2 Objectives and research questions | 12 | 9 |
| 2 | 1.4 Approach in brief | 13 | 10 |
| 2 | 1.5 Contributions | 14 | 11 |
| 2 | 1.6 Outcomes | 14 | 11 |
| 2 | 1.7 Dissertation structure | 14 | 11 |
| 1 | Chapter 2. Design | 16 | 13 |
| 2 | 2.1 Research design and positioning | 16 | 13 |
| 2 | 2.2 Technical background relevant to the design | 16 | 13 |
| 3 | 2.2.1 Scale, domain adaptation and task adaptation | 16 | 13 |
| 3 | 2.2.2 Parameter efficient fine-tuning | 17 | 14 |
| 3 | 2.2.3 BERT for extractive question answering | 17 | 14 |
| 3 | 2.2.4 MedS³, process supervision and best-of-N selection | 17 | 14 |
| 2 | 2.3 Study A design | 18 | 15 |
| 3 | 2.3.1 Data, sampling and scope | 18 | 15 |
| 3 | 2.3.2 Controlled comparison of policy and backbone | 18 | 15 |
| 3 | 2.3.3 Best-of-eight design and the majority-vote control | 19 | 16 |
| 3 | 2.3.4 Released trajectory analysis | 19 | 16 |
| 2 | 2.4 Study B design | 20 | 17 |
| 3 | 2.4.1 Task definition and metrics | 20 | 17 |
| 3 | 2.4.2 Comparator ladder | 20 | 17 |
| 3 | 2.4.3 Split strategy and known leakage exposure | 20 | 17 |
| 2 | 2.5 Evaluation and statistical design | 21 | 18 |
| 2 | 2.6 Experimental requirements and traceability | 21 | 18 |
| 2 | 2.7 Ethical, privacy and safety design | 22 | 19 |
| 2 | 2.8 Design trade-offs and artefact reuse | 23 | 20 |
| 1 | Chapter 3. Implementation | 24 | 21 |
| 2 | 3.1 Development environment and reproducibility | 24 | 21 |
| 2 | 3.2 MedS³ policy and backbone inference | 24 | 21 |
| 3 | 3.2.1 Checkpoint verification and a corrected assumption | 25 | 22 |
| 3 | 3.2.2 Prompting, decoding and answer parsing | 25 | 22 |
| 2 | 3.3 Paired comparison implementation | 25 | 22 |
| 2 | 3.4 Majority voting and PRM best-of-eight | 26 | 23 |
| 2 | 3.5 Pressure ulcer dataset construction | 26 | 23 |
| 3 | 3.5.1 Corpus | 26 | 23 |
| 3 | 3.5.2 Three generation designs | 27 | 24 |
| 2 | 3.6 Reused artefacts, frozen splits and a serialization defect | 28 | 25 |
| 2 | 3.7 BERT fine tuning and answer post-processing | 29 | 26 |
| 2 | 3.8 Baseline harness | 30 | 27 |
| 2 | 3.9 Error analysis implementation | 30 | 27 |
| 2 | 3.10 Problems encountered and how the implementation changed | 30 | 27 |
| 2 | 3.11 Differences between the proposal and the final implementation | 31 | 28 |
| 1 | Chapter 4. Experimental Results | 34 | 31 |
| 2 | 4.1 Experimental run summary | 34 | 31 |
| 2 | 4.2 Study A: policy behavior and constant-scale accuracy | 34 | 31 |
| 2 | 4.3 Study A: majority voting versus PRM best-of-eight | 35 | 32 |
| 2 | 4.4 Study A: released process-supervision data | 36 | 33 |
| 2 | 4.5 Study B: dataset verification and splits | 37 | 34 |
| 2 | 4.6 Study B: fine-tuned BERT results | 38 | 35 |
| 2 | 4.7 Study B: comparator ladder | 39 | 36 |
| 2 | 4.8 Study B: error analysis | 41 | 38 |
| 2 | 4.9 Generalization and context overlap analysis | 42 | 39 |
| 2 | 4.10 Cross-study result summary | 43 | 40 |
| 1 | Chapter 5. Analysis and Discussion | 44 | 41 |
| 2 | 5.1 RQ1: does the released MedS³ policy behave as documented? | 44 | 41 |
| 2 | 5.2 RQ2: does the process reward model add value? | 44 | 41 |
| 2 | 5.3 RQ3: adaptation at approximately constant scale | 45 | 42 |
| 2 | 5.4 RQ4: a fine-tuned 110M model against larger unadapted models | 46 | 43 |
| 3 | 5.4.1 Adaptation and architecture remain partly confounded | 46 | 43 |
| 3 | 5.4.2 Label-provenance asymmetry | 46 | 43 |
| 3 | 5.4.3 The missing condition | 47 | 44 |
| 2 | 5.5 RQ5: compute and resource efficiency | 47 | 44 |
| 2 | 5.6 What the two studies jointly show | 47 | 44 |
| 2 | 5.7 Original contribution | 48 | 45 |
| 2 | 5.8 Limitations and threats to validity | 48 | 45 |
| 2 | 5.9 Reproducibility evidence and unresolved provenance | 51 | 48 |
| 2 | 5.10 Ethical and clinical discussion | 52 | 49 |
| 1 | Chapter 6. Conclusion and Future Work | 54 | 51 |
| 2 | 6.1 Conclusion | 54 | 51 |
| 2 | 6.2 Answers to the research questions | 54 | 51 |
| 2 | 6.3 Achievement of aim and objectives | 55 | 52 |
| 2 | 6.4 Main limitations | 55 | 52 |
| 2 | 6.5 Future work | 55 | 52 |
| 3 | 6.5.1 Adapt a larger model on the same Study B dataset | 56 | 53 |
| 3 | 6.5.2 Repeat training across multiple seeds | 56 | 53 |
| 3 | 6.5.3 Rebuild the split with context grouped partitioning | 56 | 53 |
| 3 | 6.5.4 Clinician adjudicate a representative subset | 56 | 53 |
| 3 | 6.5.5 Test multiple generative prompting and few-shot conditions | 56 | 53 |
| 3 | 6.5.6 Expand the MedS³ evaluation beyond one 150-item sample | 56 | 53 |
| 3 | 6.5.7 Investigate PRM behavior across candidate-set sizes and datasets | 57 | 54 |
| 3 | 6.5.8 Measure compute and energy properly | 57 | 54 |
| 3 | 6.5.9 Resolve the corpus and oracle-removal provenance | 57 | 54 |
| 1 | Chapter 7. BCS Project Criteria and Self Reflection | 58 | 55 |
| 2 | 7.1 BCS criteria mapped to project evidence | 58 | 55 |
| 2 | 7.2 Criterion 6: critical self-evaluation | 58 | 55 |
| 3 | 7.2.1 What I did well | 58 | 55 |
| 3 | 7.2.2 What I did poorly | 59 | 56 |
| 3 | 7.2.3 Technical mistakes and incorrect assumptions | 59 | 56 |
| 3 | 7.2.4 Skills developed | 60 | 57 |
| 3 | 7.2.5 Project management, communication and time management | 60 | 57 |
| 3 | 7.2.6 What I learned about experimental software development | 61 | 58 |
| 1 | Bibliography | 62 | 59 |
| 1 | Appendix A. Proposal-to-final scope traceability | 66 | 63 |
| 1 | Appendix B. Reproducibility record and supporting detail | 67 | 64 |
| 1 | Appendix C. Key evaluation algorithms | 69 | 66 |
| 2 | C.1 multiple-choice answer parsing | 69 | 66 |
| 2 | C.2 Majority vote and PRM selection | 69 | 66 |
| 2 | C.3 Extractive answer selection | 69 | 66 |
| 1 | Appendix D. Dataset provenance completion record | 70 | 67 |
| 1 | Appendix E. AI-assistance disclosure | 71 | 68 |
| 1 | Appendix F. Dissertation-to-notebook evidence map | 72 | 69 |
| 1 | Appendix G. Limitations matrix | 74 | 71 |
| 1 | Appendix H. Provenance, licence and reproducibility record | 76 | 73 |
| 2 | H.1 Corpus sources | 76 | 73 |
| 2 | H.2 Third-party models and data | 77 | 74 |
| 2 | H.3 Reproducibility snapshot | 77 | 74 |
| 2 | H.4 Redistribution status by artefact type | 78 | 75 |
