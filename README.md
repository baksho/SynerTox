# SynerTox

> ### Work in progress
> **Stages 0-2 of the plan are implemented; no model has been trained and no results on real data exist yet.** The data pipeline, split generators with leakage checks, metrics and non-neural baselines are coded and unit-tested, but only on *synthetic* data (the real files were not reachable from the development environment), so the real-data loaders are untested. Numbers quoted for the datasets come from the data audit in [`data/audit/`](data/audit). Items marked **open** are unresolved design decisions.

**Overarching question.** *When a drug pair's synergy in cancer cells and its reported side effects are predicted from the same drug representations, which information (chemical structure, target-protein embeddings, literature text, cell-line expression) carries the signal, and how reliable are the predictions, including their uncertainty, when the pair, the drug or the cell line is new?*

The project is an honest, well-evaluated study, not a claim of a new architecture. A model is built because it is needed to answer the question.

![Architecture](docs/figures/architecture.png)

*Editable source: [`docs/figures/architecture.svg`](docs/figures/architecture.svg). The first hand-drawn draft is kept as [`architecture_original_draft.pdf`](docs/figures/architecture_original_draft.pdf).*

---

## Research questions

| # | Question | How it is answered |
|---|---|---|
| RQ1 | How much does each modality (structure, targets, text, expression) add to synergy prediction once the others are present? | Full-factorial modality ablations with shuffled-embedding negative controls. |
| RQ2 | How fast does performance fall as the test setting moves from seen pairs to new pairs, new drugs and new cell lines? | Leave-pair-out, leave-drug-out, leave-cell-line-out, optional leave-tissue-out splits, compared to a random-triplet reference. |
| RQ3 | Does a toxicity head trained on spontaneous-report data (HODDI) transfer to drug pairs from the synergy benchmark? | Train on HODDI, apply to O'Neil pairs, evaluate on the pairs with co-reports. Only 69 of 583 pairs qualify (see audit), so this is small-scale by design. |
| RQ4 | Does sharing drug encoders between the synergy and toxicity tasks help either task? | Shared-encoder model vs. two separately trained models, same budget. |
| RQ5 | Are the predictions calibrated, and does calibration degrade under the splits of RQ2? | Reliability and ECE for toxicity, interval coverage for synergy, ensembles and conformal intervals. |
| RQ6 | Is the multimodal model better than simple baselines at all? | Pair mean, cell-line mean, gradient boosting on ECFP + expression PCA, plain MLP. |

A negative answer to any of these is an acceptable result.

## Architecture in one paragraph

Each drug is encoded by three frozen or trainable encoders (a graph attention network on the SMILES graph, ESM-2 embeddings of its target proteins, a literature-LLM embedding of text about the drug), each projected to 256-D and concatenated into a per-drug vector `h`. The pair is pooled order-invariantly as `[h_A + h_B ; h_A ⊙ h_B]`, so `(A,B)` and `(B,A)` give identical outputs by construction. The **synergy head** sees the pooled pair plus the cell-line expression embedding. The **toxicity head** sees the pooled pair only, with no cell-line input. Both heads share the drug encoders and are trained jointly with masked losses, because no example carries both a synergy label and a toxicity label. Details: [`docs/DESIGN.md`](docs/DESIGN.md).

## What this project is, and is not

**Not claimed:** a new architecture. The building blocks (graph encoder, protein language model, text embedding, expression encoder, MLP heads) are standard, and multimodal synergy prediction already exists (see [Related work](#related-work)).

**What this project does:** it is an evaluation-first study that asks one question of two tasks at once. None of the following has been run yet, so each point is a planned protocol, not a result.

### What is shared with prior work (not claimed as new)

- Drug-level and cell-line-level held-out splits. SynCell uses random-pair, drug-combination, cross-drug and cross-cell-line splits; Madrigal uses split-by-pairs and split-by-drugs variants (random, by target, by ATC class); SynergyX uses a random split and a leave-drug-combination-out split.
- Stratifying error by similarity to the training drugs. Madrigal does this with Tanimoto similarity.
- Ablating modalities. Madrigal ablates modality alignment and multimodal input.
- FAERS-derived labels for combination safety. Madrigal trains on TWOSIDES, which is FAERS-derived.

### What is different (as far as the four papers below show)

1. **One model, two label sources.** Cell-line synergy (O'Neil) and FAERS-derived side effects (HODDI) are trained together from shared drug encoders. The toxicity head has no cell-line input. Madrigal predicts safety outcomes only, and uses synergy or efficacy data in downstream analyses; SynCell and SynergyX predict synergy only; SynToxProfiler scores measured dose-response data and does not predict. Only 69 of 583 O'Neil pairs have HODDI co-reports, so the transfer test (RQ3) is small-scale and will be reported that way.
2. **Shuffled-embedding negative controls.** A modality counts as informative only if the real embedding beats a shuffled copy of itself on held-out data. I did not find this control in the four papers.
3. **Calibration under each split type.** Reliability and ECE for toxicity, interval coverage for synergy, reported per split. I did not find a calibration analysis in the four papers. SynCell's discussion lists uncertainty quantification as future work.
4. **Uncertainty over drugs and cell lines.** Confidence intervals come from resampling drugs and cell lines, not only seeds. SynCell reports mean and standard deviation over five seeds with paired t-tests across seeds.
5. **Negative results are reported.** SynCell's own cross-drug result is a useful reference: with both drugs unseen, all methods it tested had AUROC of about 0.52 to 0.58, and SynCell matched the strongest baseline.

This comparison rests on reading these four papers only. It is not a systematic review, and other papers may already do some of items 1 to 4.

### How the four papers compare

| Paper | Task and labels | Inputs | Splits | Calibration | Toxicity or side effects |
|---|---|---|---|---|---|
| Madrigal (Huang et al., arXiv 2503.02781) | Combination outcomes: 158 DrugBank outcomes and 795 TWOSIDES (FAERS) outcomes | Structure, pathway knowledge graph, cell-viability and transcriptomic perturbation data, aligned by contrastive learning; handles missing modalities | Split-by-pairs; split-by-drugs (random, targets, ATC) | None found | Yes, as the main task |
| SynCell (Peng et al., arXiv 2511.17695) | Binary synergy from DrugCombDB (Loewe score, threshold 0.65), 65 drugs, 77 cell lines | ChemBERTa drug embeddings, DepMap expression, PPI and drug-target graph, disease text embeddings | Random-pair, drug-combination, cross-drug, cross-cell-line; 5 seeds | None found | No; says toxicity needs experimental follow-up |
| SynergyX (Guo et al., Brief. Bioinform. 2024) | Regression of the S score on DrugComb v1.5 (330,917 combinations) | ESPF substructure tokens for drugs; six DepMap omics types for cell lines | Random 8:1:1; leave-drug-combination-out; cross-dataset checks on O'Neil, ALMANAC and others | None found | No |
| SynToxProfiler (Ianevski et al., PLoS Comput Biol 2020) | Ranks measured drug pairs by synergy and by efficacy minus toxicity | Dose-response matrices in diseased and healthy control cells | Not applicable | Not applicable | Toxicity measured in control cells; not a predictive model |

SynergyX's text did not mention leave-cell-line-out or leave-drug-out splits.

## Datasets

| Role | Dataset | Access | Status |
|---|---|---|---|
| Synergy labels, cell-line expression | O'Neil et al. 2016 via [TDC](https://tdcommons.ai) `DrugSyn` / `oncopolypharmacology` | `PyTDC`; the file is about 1.6 GB (Harvard Dataverse pickle) | Audited |
| Toxicity labels | HODDI v2 ([TIML-Group/HODDI](https://github.com/TIML-Group/HODDI), arXiv 2502.06274), FAERS-derived drug-combination to side-effect (UMLS CUI) hyperedges | Git clone (LFS) | Audited |
| Second synergy set | ALMANAC, via TDC `drugcomb` or another route | Not yet tested; likely too large for a free Colab session | **Open** |
| Drug to protein targets (for ESM-2) | Source not chosen | | **Open** |
| Drug text (for the LLM embedding) | Public biomedical literature; source and model not chosen | | **Open** |

Datasets are not redistributed. Only small audit tables derived from them are committed.

### Data audit (actually run)

Drugs are matched across datasets by structure (SMILES, largest fragment, RDKit InChIKey; 14-character connectivity key as the main level). Scripts: [`scripts/data_audit/`](scripts/data_audit). Outputs: [`data/audit/`](data/audit). These numbers are guarded by `tests/test_audit_data.py`.

| Quantity | Value |
|---|---|
| O'Neil drugs | 38 |
| Matched to HODDI at the 14-char key | 25 (28 distinct HODDI DrugBank IDs; 3 drugs map to two IDs) |
| Matched at the stricter full InChIKey | 10 |
| Unique unordered O'Neil drug pairs / rows | 583 / 23,052 |
| Pairs with both drugs matched | 209 |
| Pairs with at least 1 / 5 / 20 / 100 HODDI co-reports | 69 (11.8%) / 26 (4.5%) / 2 (0.3%) / 0 |
| Side-effect codes per covered pair | median 4, max 39 |

What this implies: the toxicity head must be **trained on HODDI** and only **applied** to O'Neil pairs. Direct supervision on O'Neil pairs is not feasible. Matching at the 14-char key merges stereoisomers and salts, so the 25 vs. 10 gap is a real uncertainty about how many drugs are truly the same compound.

## Stage-wise execution plan

Each stage ends with a go/no-go check. If a stage fails, backtrack rather than push on. Full detail: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

| Stage | Goal | Exit criterion |
|---|---|---|
| 0. Data audit | Overlap and pair coverage between O'Neil and HODDI | **Done** (see above) |
| 1. Data pipeline | Load O'Neil via TDC and HODDI; canonical drug IDs; split generators with leakage tests | Splits provably disjoint on the held-out axis; tests pass. **Code and tests done on synthetic data; real-data loaders untested** |
| 2. Baselines | Pair mean, cell-line mean, gradient boosting, MLP on every split | Reference numbers on all splits, repeated seeds. **Code and tests done; real reference numbers still to be produced (run on Colab)** |
| 3. Synergy model | GAT + expression with symmetric pooling | Swap-invariance test passes; beats baselines on at least one split, or the negative result is recorded |
| 4. Add modalities | ESM-2 targets and literature text, with ablations | Ablation table with negative controls |
| 5. Toxicity head | Train on HODDI, evaluate on held-out HODDI drugs and on covered O'Neil pairs | Per-code AUROC/AUPR with CIs; honest report of sparsity |
| 6. Joint model | Shared encoders, masked multi-task | Compared to separate models at equal budget (RQ4) |
| 7. Calibration | Ensembles, conformal intervals, reliability under shift | Coverage and ECE per split (RQ5) |
| 8. Write-up | Report, figures, reproducible scripts | Every number regenerates from one command |

## Repository layout

```
SynerTox/
├── README.md
├── LICENSE
├── pyproject.toml
├── docs/
│   ├── DESIGN.md              model, losses, data handling, open items
│   ├── EXPERIMENTS.md         splits, metrics, baselines, ablations, calibration
│   └── figures/               architecture.svg / .png, generator script, original draft
├── data/audit/                small CSV outputs of the feasibility audit
├── scripts/data_audit/        overlap and pair-coverage scripts
├── scripts/run_baselines.py   Stage-2 runner (--synthetic, or --oneil tdc)
├── src/synertox/
│   ├── pooling.py             symmetric pair pooling
│   ├── ids.py                 SMILES -> canonical drug id (InChIKey)
│   ├── data.py                O'Neil (TDC) and HODDI loaders, toxicity table
│   ├── splits.py              split generators + leakage assertions
│   ├── metrics.py             metrics (undefined = NaN) and bootstrap CIs
│   ├── features.py            ECFP pair features, training-only expression PCA
│   ├── hoddi.py               HODDI clone/discovery/LFS pull, DrugBank -> canonical id map
│   ├── artifacts.py           hand-off of tables between stage notebooks
│   ├── plots.py               serif-font summary figures
│   ├── baselines.py           pair mean, cell-line mean, GBM, MLP; toxicity baselines
│   ├── evaluate.py            baselines x splits x seeds -> tables
│   └── synthetic.py           planted-signal stand-in data for tests
├── tests/
├── notebooks/                 one thin Colab notebook per stage (logic stays in src/)
│   ├── 01_stage1_data_pipeline.ipynb
│   └── 02_stage2_baselines.ipynb
├── configs/
└── .github/workflows/ci.yml
```

## Getting started

```bash
pip install -e ".[dev]"      # numpy, pandas, scikit-learn, scipy, rdkit, pytest
pytest -q                    # about a minute; uses synthetic data only

# Harness check on synthetic data (says nothing about drugs):
python scripts/run_baselines.py --synthetic --out results_synthetic

# Real data on Colab: open notebooks/01_stage1_data_pipeline.ipynb, then 02_stage2_baselines.ipynb
# (untested on the real files - see Known limitations). Command-line equivalent:
pip install PyTDC --no-deps && pip install -e ".[dev]"
python scripts/run_baselines.py --oneil tdc --out results \
    --hoddi_dir <HODDI positive_samples folder> --drugbank_smiles <DrugBankID2SMILES csv>
```

Neural models do not exist yet.

## Known limitations

- Stages 1-2 were tested only on synthetic data. `load_oneil_tdc` and the HODDI file-format assumptions (column names, the DrugBank-to-SMILES table) have not been run on the real files; the loaders print the real column names if they disagree.
- Baseline uncertainty: bootstrap intervals resample the held-out axis of each split (drugs, cell lines, tissues or pairs; rows for the random split), not drugs and cell lines jointly.
- The toxicity baselines use a closed-world label (a code never reported for an observed pair counts as 0); this is a design choice, not a fact about the drugs.
- HODDI is built from spontaneous adverse-event reports: not causal, confounded by indication, and not a measure of incidence.
- The `serious` flag in HODDI is almost always positive (about 91% in the covered pairs) and its meaning is not verified, so it is not used as a label.
- 23.8% of HODDI drugs have no usable SMILES, which limits the structure encoder on the toxicity side.
- Synergy (cell-line assay) and side effects (patient reports) measure different things. The shared encoder is a hypothesis to test, not an assumption.
- O'Neil has 38 drugs, so leave-drug-out results will have wide intervals.

## Related work

Positioning only, not a novelty claim. All entries were checked in December 2026 for title, authors and identifiers against arXiv abstract pages, the publisher page (SynergyX), PubMed or search results. For the four papers compared above, the task, inputs, splits, calibration and toxicity columns come from their full text: Madrigal and SynCell via the most relevant pages of the PDF (not every page), SynergyX and SynToxProfiler via the publisher and PubMed Central text. The HODDI, TDC, O'Neil, ESM-2 and GAT entries were not read beyond their abstract pages.

- (Madrigal) Huang Y, Su X, Ullanat V, Moon I, Liang I, Clegg L, Olabode D, Johnson R, Ho N, Gibbs M, Gusev A, John B, Zitnik M. *Multimodal AI predicts clinical outcomes of drug combinations from preclinical data.* arXiv 2503.02781.
- (SynergyX) Guo Y, Hu H, Chen W, Yin H, Wu J, Hsieh C-Y, He Q, Cao J. *SynergyX: a multi-modality mutual attention network for interpretable drug synergy prediction*. Briefings in Bioinformatics, Volume 25, Issue 2, March 2024. doi:10.1093/bib/bbae015.
- (SynCell) Peng K, Ye K, Liang H, Wang R, Gao S, Wang R, Chen C, Wen J. *SynCell: Contextualized Drug Synergy Prediction*. arXiv 2511.17695.
- (SynToxProfiler) Ianevski A, Timonen S, Kononov A, Aittokallio T, Giri AK. *SynToxProfiler: An interactive analysis of drug combination synergy, toxicity and efficacy*. PLoS Computational Biology 2020. doi:10.1371/journal.pcbi.1007604. (Prioritises drug pairs by combined synergy, efficacy and toxicity from dose-response screens in healthy and diseased cells. It is a measurement-analysis tool, not a predictive model.)
- (HODDI) Wang Z, Shi Y, Liu X, Chen C, Wen J, Wang R. *HODDI: A Dataset of High-Order Drug-Drug Interactions for Computational Pharmacovigilance*. arXiv:2502.06274.
- (TDC) Huang K, Fu T, Gao W, Zhao Y, Roohani Y, Leskovec J, Coley CW, Xiao C, Sun J, Zitnik M. *Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery and Development*. arXiv:2102.09548.
- (O'Neil) O'Neil J, Benita Y, Feldman I, et al. *An Unbiased Oncology Compound Screen to Identify Novel Combination Strategies*. Molecular Cancer Therapeutics, 2016, 15(6): 1155-62. PubMed ID 26983881. doi:10.1158/1535-7163.MCT-15-0843.
- (ESM-2) Lin Z, Akin H, Rao R, Hie B, et al. *Evolutionary-scale prediction of atomic-level protein structure with a language model*. Science, 2023; 379(6637): 1123-1130. doi:10.1126/science.ade2574.
- (GAT) Veličković P, Cucurull G, Casanova A, Romero A, Liò P, Bengio Y. *Graph Attention Networks*. arXiv:1710.10903.

## License

MIT. See [`LICENSE`](LICENSE). Third-party datasets keep their own licences (HODDI's repository is MIT; check TDC/O'Neil terms before redistribution).
