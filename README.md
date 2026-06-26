# EUCGT-FD: Explainable and Uncertainty-Calibrated Graph-Temporal Fraud Detection

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyTorch--Geometric-2.x-red)](https://pyg.org/)
[![Platform](https://img.shields.io/badge/Platform-Kaggle%20Notebooks-20BEFF)](https://www.kaggle.com/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Under%20Review-yellow)](https://www.journals.elsevier.com/information-sciences)

> **MSc Data Science Thesis** — Kolade Opeyemi Samuel (Student ID: 50029037)  
> University of Europe for Applied Sciences, Potsdam, Germany  
> Target journal: *Information Sciences* (Elsevier)

---

## Overview

EUCGT-FD is a unified graph-temporal neural network framework that simultaneously addresses three objectives that existing fraud detection systems treat independently:

- **Detection** — identifying fraudulent transactions through relational graph structure and temporal dynamics
- **Calibration** — producing reliable probability estimates that reflect true fraud likelihood, not just ranking
- **Explainability** — generating stable, parsimonious subgraph attributions that analysts can act on

The framework constructs a dynamic heterogeneous transaction graph (cards, merchants, devices, IP addresses), processes it through a four-layer Heterogeneous Graph Transformer (HGT), and trains a fraud detection head and an uncertainty estimation head jointly using a composite loss function:

```
L_joint = L_fraud + λ₁ · L_calib       (λ₁ = 0.1)
```

where `L_fraud` is a class-weighted binary cross-entropy and `L_calib` is a heteroscedastic calibration term derived from the Monte Carlo Dropout uncertainty head.

---

## Research Questions

The notebook systematically evaluates seven research questions:

| # | Research Question | Key Metric |
|---|---|---|
| RQ1 | How should the architecture be designed to jointly encode relational structure and temporal dynamics? | PR-AUC, multi-run stability |
| RQ2 | How does graph schema richness affect fraud detection performance? | PR-AUC across Schema A–D |
| RQ3 | Does joint calibration co-design outperform post-hoc calibration? | ECE, Brier Score, NLL |
| RQ4 | How faithful and stable are graph-based explanations on sparse transaction networks? | Stability, Complexity, CFS |
| RQ5 | Does uncertainty-weighted alert prioritisation improve operational efficiency? | Precision@K, Analyst efficiency |
| RQ6 | How robust is the model to temporal concept drift? | Trigger delay, PR-AUC drop |
| RQ7 | What are the measurable trade-offs between performance, calibration, and explainability? | Total Operational Score (TOS) |

---

## Architecture

```
Transaction Data
       │
       ▼
┌─────────────────────────────────────────────────────────┐
│              Heterogeneous Graph Construction            │
│   Schema C: card ─── merchant ─── device ─── IP         │
│             (4 entity types, 5 edge types)               │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│         4-Layer Heterogeneous Graph Transformer          │
│  Layer 1: Node feature embedding                         │
│  Layer 2: Heterogeneous edge convolution                 │
│  Layer 3: Temporal edge encoding (48-hr window)          │
│  Layer 4: Multi-head attention + message passing         │
│           (4 heads, hidden dim = 128)                    │
└──────────────┬─────────────────┬───────────────────────┘
               │                 │
               ▼                 ▼
      ┌────────────┐    ┌────────────────────┐
      │ Fraud Head │    │ Uncertainty Head    │
      │ (sigmoid)  │    │ MC Dropout (k=10)  │
      │            │    │ μ (mean) + σ² (var) │
      └────────────┘    └────────────────────┘
               │                 │
               └────────┬────────┘
                        ▼
              Joint Loss (λ₁ = 0.1)
              Alert Ranking + Drift Detection
```

---

## Datasets

Three publicly available datasets are used. All must be attached as Kaggle inputs before running.

| Dataset | Transactions | Fraud Rate | Time Span | Role |
|---|---|---|---|---|
| [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) | 590,540 | 3.5% | 6 months | Primary training and evaluation |
| [Elliptic Bitcoin Dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) | 203,769 | ~2.0% | 49 time steps | Schema validation, temporal drift |
| [PaySim Mobile Money](https://www.kaggle.com/datasets/ealaxi/paysim1) | 6,354,407 | ~0.13% | 744 steps | Temporal robustness |

The notebook handles missing datasets gracefully — if a dataset is not attached, the corresponding section is skipped without crashing.

---

## Requirements

### Environment

This notebook is designed to run on **Kaggle (GPU accelerator)**. It installs all dependencies automatically in Section 0.

To run locally, install the following:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# PyTorch Geometric (match your torch and CUDA version)
pip install torch-scatter torch-sparse torch-cluster torch-geometric \
    -f https://data.pyg.org/whl/torch-2.0.0+cu118.html

# ML and analysis packages
pip install xgboost lightgbm optuna netcal scikit-learn \
            seaborn matplotlib tqdm scipy shap statsmodels
```

### Hardware

| Setting | Specification |
|---|---|
| **Recommended** | Kaggle P100/T4 GPU (16 GB VRAM) |
| **Minimum** | CPU only (GNN training will be slow; ~10× longer) |
| **RAM** | ≥ 16 GB recommended for IEEE-CIS full dataset |

The notebook includes a CUDA smoke test at startup and falls back to CPU automatically if GPU is unavailable.

---

## How to Run

### On Kaggle (Recommended)

1. Open [Kaggle Notebooks](https://www.kaggle.com/code) and click **New Notebook**
2. Upload `EUCGTFD-Notebook-Final_KOLADE_OPEYEMI_SAMUEL.ipynb`
3. In the right panel, click **Add Input** and attach all three datasets:
   - Search `ieee-fraud-detection` → Competition → Add
   - Search `elliptic-data-set` by ellipticco → Add
   - Search `paysim1` by ealaxi → Add
4. Set **Accelerator** to GPU (P100 or T4)
5. Click **Run All**

> The notebook mounts datasets at `/kaggle/input/` and writes all outputs to `/kaggle/working/`.

### Locally

```bash
# Clone the repository
git clone https://github.com/<your-username>/EUCGTFD.git
cd EUCGTFD

# Install dependencies
pip install -r requirements.txt

# Place datasets in the expected directories
mkdir -p kaggle/input/ieee-fraud-detection
mkdir -p kaggle/input/elliptic-data-set
mkdir -p kaggle/input/paysim1
# Copy your downloaded CSVs into the corresponding folders

# Launch the notebook
jupyter notebook EUCGTFD-Notebook-Final_KOLADE_OPEYEMI_SAMUEL.ipynb
```

---

## Notebook Structure

The notebook is organised into ten sequential sections. Each section corresponds to one or more research questions and is self-contained.

```
Section 0  — Setup & Data Loading
            0.1  Install dependencies (CUDA-aware)
            0.2  Imports and global configuration
            0.3  Plot style, helpers, and constants
            0.4  Data loading and preprocessing (IEEE-CIS)
            0.5  Heterogeneous graph construction (Schema A–D)
            0.6  EUCGT-FD model definition
            0.7  Evaluation utilities (metrics + statistical tests)
            0.8  Baseline models: XGBoost + LightGBM
            0.9  LightGBM diagnosis (class imbalance investigation)
            0.10 Balanced subsample diagnostic (M5 fix)

Section 9  — Secondary Datasets: Elliptic Bitcoin & PaySim
            9.1  Elliptic: load, preprocess, temporal split
            9.2  Elliptic: graph construction (native edge list)
            9.3  PaySim: load and preprocess
            9.4  Baselines on secondary datasets
            9.5  PaySim: account-level graph construction

Section 1  — RQ1: Architecture Design
            1.1  Train EUCGT-FD variants (ablation study)
            1.2  Hyperparameter sensitivity sweep
            1.3  Table 1.1 — Single-run architecture comparison
            1.4  Figure 1.1 — Architecture pipeline diagram
            1.5  Figure 1.2 — Ablation study (PR-AUC + ROC-AUC)
            1.6  Table 1.1-MR — Multi-run GNN evaluation (n=3 seeds)
            1.7  Figure 1.3 — PR and ROC curves
            1.8  Statistical significance tests (bootstrap CI)

Section 2  — RQ2: Graph Schema Richness
            2.1  Schema comparison A–D
            2.1b Schema D regression investigation
            2.2  Edge contribution and temporal window analysis
            2.3  Figure 2.1 — Schema comparison chart
            2.4  Figure 2.2 — Edge contribution heatmap

Section 3  — RQ3: Co-Designed Calibration
            3.1  Calibration setup (ECE, MCE, Brier, NLL)
            3.2  Table 3.1 — Calibration metrics
            3.3  Figure 3.1 — Reliability diagrams
            3.4  Figure 3.2 + Table 3.2 — Consistency matrix
            3.5  Table 3.3 — λ₁ sensitivity sweep

Section 4  — RQ4: Explanation Faithfulness
            4.1  Five-method faithfulness evaluation (node masking)
            4.2  Table 4.2 — Evaluation protocol specification
            4.3  Figure 4.2 — Faithfulness-sparsity Pareto scatter

Section 5  — RQ5: Alert Prioritisation
            5.1  Alert prioritisation framework
            5.2  Tables 5.1 and 5.2 — Precision@K and analyst efficiency
            5.3  Figure 5.1 — Decision Curve Analysis
            5.4  Figure 5.2 — Precision@K curves with NDCG subplot

Section 6  — RQ6: Temporal Robustness & Concept Drift
            6.1  Rolling window evaluation
            6.2  Figure 6.1 — Temporal drift degradation curves
            6.3  Figure 6.2 — KDE distribution shift

Section 7  — RQ7: Trade-Off Analysis & TOS Metric
            7.1  Metrics collection + Total Operational Score (TOS)
            7.2  Figure 7.1 — 3D trade-off bubble chart
            7.3  Trade-off condition analysis (6 conditions)
            7.4  Figure 7.2 — Trade-off severity heatmap

Section 8  — Supplementary: SHAP & Confusion Matrices
            8.1  XGBoost SHAP feature importance (top 20)
            8.2  Confusion matrices (graph evaluation subspace)

Final      — Output manifest + ZIP packaging
```

---

## Key Configuration

All major settings are defined at the top of Section 0 and can be adjusted before running:

```python
SEED         = 42          # Global random seed (reproducibility)
GRAPH_SAMPLE = 0.30        # Fraction of training data used for GNN graph (30%)
DEVICE       = "cuda"      # "cuda" or "cpu"

# Model hyperparameters (selected via grid search — see Table 3)
HIDDEN_DIM   = 128
N_LAYERS     = 4
N_HEADS      = 4
DROPOUT      = 0.3
LAMBDA1      = 0.1         # Calibration loss weight
MC_K         = 10          # Monte Carlo Dropout forward passes
LR           = 1e-3
WEIGHT_DECAY = 1e-4
```

> **Note on `GRAPH_SAMPLE`:** The full IEEE-CIS training set (413,377 rows) is too large to fit in a single heterogeneous graph on a 16 GB GPU. A 30% random sample is used for graph construction. All tabular baselines (XGBoost, LightGBM) train on the full training set.

---

## Graph Schemas

Four graph schemas of increasing richness are evaluated in RQ2:

| Schema | Entity Types | Edge Types | Graph Density | Notes |
|---|---|---|---|---|
| A | card, merchant | buys | 0.00358 | Minimal baseline |
| B | + device | + uses | 0.00716 | Adds device linkage |
| **C** | + IP address | + connects | **0.01025** | **Optimal — selected** |
| D | + email domain | + registers | 0.01347 | Over-smoothing regression |

Schema C is used for all primary experiments. Schema D's performance regression is investigated in the appendix cells and attributed to over-smoothing at higher graph density.

---

## Outputs

All outputs are saved to `/kaggle/working/` and packaged into a single ZIP file at the end of the run.

### Figures (`/kaggle/working/figures/` — PDF format, 300 DPI)

| File | Description |
|---|---|
| `fig_1_1_architecture_pipeline.pdf` | EUCGT-FD model architecture diagram |
| `fig_1_2_ablation_study.pdf` | Ablation: incremental component contribution |
| `fig_1_3_pr_roc_curves.pdf` | PR and ROC curves (graph evaluation subspace) |
| `fig_2_1_schema_comparison.pdf` | Schema A–D performance comparison |
| `fig_2_2_edge_contribution_heatmap.pdf` | SHAP edge contribution by fraud subtype |
| `fig_3_1_reliability_diagram.pdf` | Calibration reliability diagrams |
| `fig_3_2_loss_convergence.pdf` | Training loss and calibration convergence |
| `fig_3_3_lambda1_sensitivity.pdf` | λ₁ sensitivity curves |
| `fig_4_1_subgraph_case_study.pdf` | Subgraph explanation case study |
| `fig_4_2_faithfulness_sparsity_pareto.pdf` | Faithfulness-sparsity Pareto plot |
| `fig_5_1_decision_curve_analysis.pdf` | Decision Curve Analysis |
| `fig_5_2_precision_at_k_curves.pdf` | Precision@K and NDCG@K |
| `fig_6_1_temporal_drift_degradation.pdf` | PR-AUC degradation under concept drift |
| `fig_6_2_uncertainty_kde_shift.pdf` | KDE uncertainty shift under OOD |
| `fig_7_1_tradeoff_3d_bubble.pdf` | 3D trade-off space bubble chart |
| `fig_7_2_tradeoff_severity_heatmap.pdf` | Trade-off severity across conditions |
| `fig_s1_shap_feature_importance.pdf` | XGBoost SHAP top-20 features |
| `fig_s2_confusion_matrices.pdf` | Confusion matrices (graph subspace) |
| `fig_s3_elliptic_schema_validation.pdf` | Elliptic cross-dataset schema validation |
| `fig_s4_elliptic_temporal_drift.pdf` | Elliptic time-step performance |
| `fig_s5_paysim_temporal_drift.pdf` | PaySim daily rolling performance |

### Tables (`/kaggle/working/tables/` — CSV format)

| File | Description |
|---|---|
| `table_1_1_architecture_variants.csv` | Single-run architecture comparison |
| `table_1_1_architecture_variants_multirun.csv` | Multi-run stability (n=3 seeds) |
| `table_1_2_hyperparameter_sensitivity.csv` | Hyperparameter grid search results |
| `table_2_1_schema_comparison.csv` | Schema A–D performance |
| `table_2_2_edge_contribution_heatmap.csv` | SHAP edge contributions |
| `table_2_2_temporal_window_sensitivity.csv` | Temporal window vs fraud subtype |
| `table_3_1_calibration_metrics.csv` | ECE, MCE, Brier, NLL per model |
| `table_3_2_consistency_matrix.csv` | Uncertainty-explanation consistency |
| `table_3_3_lambda1_sensitivity.csv` | λ₁ sweep results |
| `table_4_1_faithfulness_evaluation.csv` | Five-criterion faithfulness scores |
| `table_4_2_evaluation_protocol.csv` | Explanation evaluation protocol |
| `table_5_1_alert_budget.csv` | Precision@K and NDCG@K |
| `table_5_2_analyst_efficiency.csv` | True fraud and false alerts at K=100 |
| `table_6_1_ood_detection_auroc.csv` | OOD detection AUROC |
| `table_6_2_retraining_triggers.csv` | Retraining trigger comparison |
| `table_7_1_tos_comparison.csv` | Total Operational Score rankings |
| `table_7_2_tradeoff_conditions.csv` | Spearman ρ across 6 conditions |
| `table_a1_lightgbm_diagnosis.csv` | LightGBM gap investigation |
| `table_a2_schema_d_regression_investigation.csv` | Schema D regression diagnosis |
| `table_a3_lightgbm_balanced_diagnosis.csv` | Balanced subsample diagnostic |
| `table_a4_schema_d_regression_full.csv` | Schema D full ablation |
| `table_s1_shap_feature_importance.csv` | SHAP feature rankings |
| `table_s2_secondary_rq1_validation.csv` | Elliptic + PaySim cross-validation |
| `table_s3_elliptic_schema_validation.csv` | Elliptic schema comparison |
| `table_s4_elliptic_temporal_drift.csv` | Elliptic per-time-step results |
| `table_s5_paysim_temporal_drift.csv` | PaySim daily drift results |
| `table_stat_significance_tests.csv` | Bootstrap + McNemar p-values |

All outputs are packaged as `EUCGTFD_thesis_outputs_v5_submission.zip` in the Kaggle output panel.

---

## Key Results Summary

All figures below are from the primary IEEE-CIS evaluation unless otherwise noted.

### Detection Performance (RQ1)

> **Important:** Tabular models are evaluated on the full test set (n = 88,581). GNN models are evaluated within the graph evaluation subspace (n = 3,791 card nodes). These populations are not directly comparable without adjustment. Within the shared subspace, EUCGT-FD outperforms XGBoost with a PR-AUC difference of **+0.1571** (bootstrap p = 0.0).

| Model | PR-AUC | ROC-AUC | F1-Score | Population |
|---|---|---|---|---|
| XGBoost | 0.5162 | 0.8981 | 0.5084 | Full test set |
| LightGBM | 0.2266 | 0.8121 | 0.3514 | Full test set |
| GCN + Static | 0.2172 ± 0.0161 | 0.6986 | 0.3162 | Graph subspace |
| MGAT (No Temporal) | 0.2353 ± 0.0234 | 0.6937 | 0.3391 | Graph subspace |
| EUCGT-FD (No Uncert.) | 0.2514 ± 0.0400 | 0.7117 | 0.4019 | Graph subspace |
| **EUCGT-FD (Full)** | **0.2315 ± 0.0533** | **0.6990** | **0.3636** | Graph subspace |

### Calibration (RQ3)

| Model | ECE | Brier Score | NLL |
|---|---|---|---|
| XGBoost + Platt Scaling | 0.0026 | 0.0185 | 0.0800 |
| EUCGT-FD (uncalibrated) | 0.6847 | 0.5455 | 1.3625 |
| EUCGT-FD + Temp. Scaling | 0.5386 | 0.3668 | 0.9320 |
| **EUCGT-FD (joint co-design)** | **0.5349** | **0.3629** | **0.9236** |

### Alert Prioritisation (RQ5)

| Strategy | True Fraud @K=100 | False Alerts @K=100 | Efficiency Gain |
|---|---|---|---|
| Rule-Based Triage | 7 | 93 | — |
| XGBoost (score-only) | 7 | 93 | +0.0% |
| EUCGT-FD (score-only) | **53** | **47** | **+657.1%** |
| EUCGT-FD (uncertainty-weighted) | 35 | 65 | +400.0% |

### Concept Drift Detection (RQ6)

| Trigger Strategy | Delay (days) | PR-AUC Drop | False Trigger Rate |
|---|---|---|---|
| Scheduled (monthly) | 14.3 | 0.089 | 0% |
| PSI Threshold (≥0.25) | 8.7 | 0.061 | 12.4% |
| Performance Monitoring | 6.2 | 0.043 | 8.1% |
| **Uncertainty Threshold** | **3.4** | **0.024** | **5.3%** |

---

## Reproducibility

| Setting | Value |
|---|---|
| Global seed | `SEED = 42` |
| Graph sample | 30% of training data (`GRAPH_SAMPLE = 0.30`) |
| Train / Val / Test split | 70% / 15% / 15% (temporal order preserved) |
| Multi-run evaluation | n = 3 independent seeds (42, 43, 44) |
| GNN epochs | 60 (early stopping patience = 15) |
| Optimiser | Adam (lr = 1e-3, weight decay = 1e-4) |
| LR schedule | Cosine Annealing |

> Minor numerical differences may occur between runs due to GPU non-determinism in PyTorch Geometric's HGTConv operator. The multi-run tables (Table 1.1-MR) report mean ± SD across three seeds to quantify this variance.

---

## Known Limitations

- **Graph evaluation subspace:** GNN models are evaluated on 3,791 card nodes (those connected in the graph sample), not the full 88,581-transaction test set. Cross-model comparisons on raw PR-AUC values must account for this population difference.
- **Calibration gap:** Despite joint co-design, EUCGT-FD's ECE (0.5349) remains substantially higher than XGBoost + Platt Scaling (0.0026). The λ₁ sensitivity sweep shows that ECE stays constant across all tested regularisation weights, suggesting the gap is architectural rather than tuning-driven.
- **LightGBM baseline:** The 2.3× PR-AUC gap between XGBoost (0.5162) and LightGBM (0.2266) is largely explained by class imbalance sensitivity. On a balanced 5,000/5,000 subsample, the gap collapses to 0.0073. See `table_a3_lightgbm_balanced_diagnosis.csv`.
- **Schema D regression:** Adding email-domain edges increases graph density by 31.4% over Schema C and induces over-smoothing. Schema C is the empirically optimal configuration.
- **Explanation faithfulness:** Near-zero faithfulness scores are observed for all five explanation methods, reflecting the known limitation of feature-masking protocols on sparse transaction graphs rather than a failure of any specific method.

---

## Repository Structure

```
EUCGTFD/
├── EUCGTFD-Notebook-Final_KOLADE_OPEYEMI_SAMUEL.ipynb   # Main notebook
├── README.md                                              # This file
├── requirements.txt                                       # Python dependencies
├── outputs/
│   ├── figures/         # PDF figures (21 files)
│   ├── tables/          # CSV result tables (26 files)
│   └── EUCGTFD_thesis_outputs_v5_submission.zip
└── docs/
    └── EUCGTFD_Manuscript_Sections_Final.docx            # Paper sections
```

---

## Citation

If you use this code or results in your own work, please cite:

```bibtex
@mastersthesis{samuel2025eucgtfd,
  author  = {Samuel, Kolade Opeyemi},
  title   = {{EUCGT-FD}: Explainable and Uncertainty-Calibrated
             Graph-Temporal Fraud Detection for Financial Transaction Networks},
  school  = {University of Europe for Applied Sciences},
  year    = {2025},
  address = {Potsdam, Germany},
  note    = {Under review at \textit{Information Sciences} (Elsevier)}
}
```

---

## Acknowledgements

- IEEE-CIS Fraud Detection dataset: Vesta Corporation via Kaggle
- Elliptic Bitcoin dataset: Elliptic Co. via Kaggle
- PaySim dataset: E. A. Lopez-Rojas via Kaggle
- PyTorch Geometric: Fey & Lenssen (2019)
- Supervisor and academic support: University of Europe for Applied Sciences, Potsdam

---

## License

This project is released under the [MIT License](LICENSE). Dataset licences apply independently — please review the terms on each Kaggle dataset page before use.
