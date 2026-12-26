# Design

Status: plan. Implemented so far: symmetric pooling, drug ids, splits, metrics, non-neural baselines (tested on synthetic data only). The model described here does not exist yet. Dimensions are indicative. Open decisions are listed at the end.

## 1. Problem setting

- **Synergy task.** Input: drug pair (A, B) and a cancer cell line c. Output: a scalar synergy score from the O'Neil data in TDC. The synergy score used is whatever TDC provides in its `Y` column; its definition must be read from the TDC/O'Neil documentation before training (**open**).
- **Toxicity task.** Input: drug pair (A, B). Output: a multi-label vector over the K most frequent UMLS side-effect codes in HODDI v2. K is not fixed; the working range is about 20 to 50 (**open**). No cell line is involved.

The two tasks have disjoint label sources, so no training example has both labels.

## 2. Modalities and encoders

| Modality | Input | Encoder | Native dim | Projected |
|---|---|---|---|---|
| Structure | SMILES to molecular graph | Graph attention network, one set of weights for A and B | 512 | 256 |
| Targets | Sequences of the drug's target proteins | ESM-2 (frozen), pooled over the target set | 1280 | 256 |
| Text | Public biomedical literature about the drug | Literature LLM encoder (frozen) | 1024 | 256 |
| Cell line | Expression profile | MLP or autoencoder | 256 | 256 |

The 1280-D figure is consistent with the 650M-parameter ESM-2 model, which is **unverified**. The LLM and the 1024-D size are carried over from the first draft; the model is not chosen. Drug-side modalities are per drug and shared between A and B. The cell-line modality is per row.

## 3. Pair pooling

Per-drug vector: `h = [z_gnn ; z_plm ; z_llm]` (768-D). Pair representation: `p = [h_A + h_B ; h_A ⊙ h_B]` (1536-D). Both terms are commutative, so `p(A,B) = p(B,A)` exactly. This is enforced by a unit test with exact equality (`tests/test_pooling.py`).

A known weakness: sum and product pooling cannot represent directional effects. Synergy in this benchmark is treated as symmetric. If directional data is ever used, this changes.

## 4. Heads

- **Synergy head**: MLP on `[p ; z_cell]` (1792-D) to one scalar. Hidden sizes to be tuned (the first draft used 1024, 512, 64 and is not binding).
- **Toxicity head**: MLP on `p` only (1536-D) to K logits. It never sees `z_cell`. The reason is physical: side-effect labels come from patient reports with no cell line, so a cell-line input would have nothing to learn from and would have to be fabricated at train time.

## 5. Training

Masked multi-task loss over a mixed stream of batches:

```
L = 1[row has synergy label] * L_syn  +  λ * 1[row has toxicity label] * L_tox
```

- `L_syn`: mean squared error (a Huber variant is a candidate).
- `L_tox`: binary cross-entropy over K codes; class weighting to be decided given heavy imbalance.
- Each batch is drawn from one source, so each row contributes to exactly one term.
- λ is a hyperparameter. A gradient-conflict check between the two losses on the shared encoders is planned as a diagnostic, not a fix.
- Baseline for RQ4: the same architecture trained on each task alone.

## 6. Why the toxicity head is trained on HODDI and applied to O'Neil

From the audit: only 69 of 583 O'Neil drug pairs have at least one HODDI co-report, and only 2 have 20 or more. That is too thin to train on, so HODDI pairs are the training data, and the O'Neil pairs are an out-of-distribution application set. Evaluation on those 69 pairs is reported with confidence intervals and is not the main toxicity result; the main result is held-out HODDI drugs.

## 7. Drug identity and matching

Drugs are identified by structure: SMILES, largest fragment (for complex metals, `MetalDisconnector` and no fragment choosing), RDKit InChIKey. The 14-character key matches connectivity and merges stereoisomers and salts; the 27-character key is stricter. Both levels are reported. Known failure: hypervalent platinum SMILES with explicit hydrogens can yield empty InChIKeys in RDKit, handled by lenient parsing in `scripts/data_audit/overlap_check.py`.

## 8. Calibration and uncertainty

- Toxicity: reliability diagrams and ECE per code and pooled; temperature scaling fit on a validation split that matches the test shift.
- Synergy: prediction intervals via deep ensembles and split-conformal; report empirical coverage at the nominal level on every split of `EXPERIMENTS.md`.
- The question is whether calibration holds under the split types, not only on random splits.

## 9. Leakage controls

- Canonical drug IDs are assigned once and used for splitting.
- Split generators are unit-tested: for leave-drug-out, no test pair contains a drug seen in training; for leave-cell-line-out, no test row has a training cell line.
- HODDI drugs that match O'Neil test drugs are excluded from toxicity training when evaluating on those O'Neil drugs.
- Normalisation statistics (e.g. expression scaling) are fit on training folds only.

## 10. Open items

1. Source for drug to protein targets (and which proteins count).
2. LLM text source and model, and how to avoid leaking label information through literature.
3. HODDI negative-sample format and the side-effect name table.
4. Meaning of HODDI's `serious` field.
5. Dimension and preprocessing of TDC's `Cell_Line` expression vectors.
6. A second synergy dataset (ALMANAC route).
7. K for the side-effect codes, and the minimum support per code.
8. All evaluation code is untested on real data.
