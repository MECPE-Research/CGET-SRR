# CGET-SRR

**Cross-Granularity Evidence Transfer and Set-Aware Relation Refinement for Multimodal Emotion-Cause Pair Extraction in Conversations**

CGET-SRR is a unified framework for multimodal emotion-cause pair extraction in conversations (MECPE). It identifies emotional utterances and their corresponding cause utterances by combining fine-grained evidence with interactions among candidate causes.

## Overview

CGET-SRR addresses two granularity mismatches in MECPE: the gap between utterance-level supervision and token-level cause evidence, and the gap between independent pair scoring and cause-set inference. The framework combines:

- **Query-conditioned representations:** four task-specific query roles (E, C, EC and CE) identify emotional and causal utterances and retrieve their potential counterparts in both directions.
- **Cross-granularity evidence transfer:** explicit span localization and implicit evidence learning use separate scoring heads in the source domain. The transferable encoder and implicit evidence head retrieve emotion-specific cause evidence in the target domain.
- **Set-aware relation refinement:** fine-grained evidence guides interactions among candidate causes of the same emotion. Bounded score corrections recover missed causes and suppress spurious pairs.

Experiments cover ECF, ConvECPE and MECAD. CGET-SRR achieves the highest reported Emotion F1 on all three datasets and the highest Pair F1 on ConvECPE and MECAD among the methods compared in the paper. On ECF, the reported Pair F1 remains below RPCL and DEC-Debate.

## Datasets

The datasets used in this study are available through their original repositories.

### Target-domain datasets

| Dataset | Official repository | Role |
| --- | --- | --- |
| ECF | [NUSTM/MECPE](https://github.com/NUSTM/MECPE) | Main evaluation dataset |
| ConvECPE | [SenticNet/ECPEC](https://github.com/SenticNet/ECPEC) | Cross-corpus evaluation |
| MECAD | [redifinition/MECAD-MECTEC](https://github.com/redifinition/MECAD-MECTEC) | Cross-corpus evaluation |

### Source-domain dataset

- [ECDaily](https://github.com/NUSTM/ECDaily): provides annotated cause spans for source-domain supervision.

Obtain the datasets and any required features according to the terms of their original releases. No dialogue records, partition files, media, extracted features, or pretrained checkpoints are redistributed in this repository.

## Main Results

The tables below reproduce the complete comparison in **Table B.3** of the submitted manuscript, including every entry in the main-text Table 1. We report precision (P), recall (R), and F1 for emotion, cause, and emotion-cause pair extraction, expressed as percentages. The best F1 in each task and dataset is shown in **bold**.

These are manuscript-reported benchmark results, not newly generated results from this code release. CGET-SRR results follow the main-text single-run reporting protocol; RPCL results are means over three runs. An en dash (–) indicates an unreported or noncomparable score. DEC-Debate's weighted seven-class Emotion F1 on ECF is excluded from the binary Emotion F1 column, as in the manuscript.

### ECF

| Method | Emotion P | Emotion R | Emotion F1 | Cause P | Cause R | Cause F1 | Pair P | Pair R | Pair F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MulT (2019) | – | – | – | 55.19 | 53.43 | 54.79 | 30.48 | 37.85 | 39.02 |
| MMGCN (2021) | – | – | – | 56.51 | 54.82 | 55.30 | 35.43 | 38.19 | 37.48 |
| MM-DFN (2022a) | – | – | – | 54.28 | 56.35 | 55.17 | 37.90 | 39.08 | 38.10 |
| UniMSE (2022b) | – | – | – | 56.55 | 57.09 | 56.73 | 44.48 | 54.25 | 49.08 |
| MECPE-2steps (2023) | – | – | – | 57.76 | 56.71 | 57.09 | 49.43 | 53.76 | 51.32 |
| GA2MIF (2024) | – | – | – | 56.48 | 58.33 | 56.67 | 46.15 | 54.26 | 50.16 |
| UniMEEC (2024) | – | – | – | 59.87 | 58.85 | 59.18 | 49.88 | 59.29 | 54.61 |
| GPT-4o (2024) | 45.17 | 78.62 | 57.37 | 57.02 | 84.85 | 68.21 | 32.90 | 61.13 | 42.78 |
| HiLo (2025a) | 75.46 | 83.66 | 79.35 | 65.72 | 80.31 | 72.28 | 51.78 | 59.69 | 55.45 |
| M3HG (2025) | 71.36 | 75.11 | 73.19 | 72.32 | 68.40 | 70.30 | 58.03 | 52.05 | 54.88 |
| AHMRC (2025b) | 78.77 | 75.65 | 77.18 | 71.69 | 74.40 | 72.70 | 59.28 | 56.00 | 57.60 |
| MTML (2026) | 77.69 | 81.71 | 79.65 | 68.98 | 78.25 | 73.29 | 58.53 | 53.22 | 55.72 |
| RPCL (2026) | 79.59 | 77.14 | 78.32 | 69.28 | 76.39 | 72.65 | 52.20 | 66.00 | 58.29 |
| DEC-Debate (2026) | – | – | – | – | – | **76.20** | 69.51 | 55.52 | **61.73** |
| **CGET-SRR (ours)** | 79.75 | 83.25 | **80.25** | 68.93 | 89.30 | 74.31 | 56.68 | 60.97 | 55.78 |

### ConvECPE

| Method | Emotion P | Emotion R | Emotion F1 | Cause P | Cause R | Cause F1 | Pair P | Pair R | Pair F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MulT (2019) | – | – | – | 75.15 | 71.43 | 73.05 | 44.61 | 52.59 | 48.74 |
| MMGCN (2021) | – | – | – | 78.57 | 74.52 | 76.07 | 42.18 | 42.67 | 42.11 |
| MM-DFN (2022a) | – | – | – | 79.84 | 74.11 | 76.90 | 46.79 | 50.36 | 48.50 |
| UniMSE (2022b) | – | – | – | 80.37 | 73.09 | 75.58 | 44.24 | 49.33 | 46.69 |
| MECPE-2steps (2023) | 80.15 | 78.82 | 79.48 | 72.87 | 84.64 | 78.32 | 52.60 | 48.30 | 50.36 |
| GA2MIF (2024) | – | – | – | 81.42 | 75.36 | 78.71 | 46.54 | 48.59 | 47.40 |
| UniMEEC (2024) | – | – | – | 87.21 | 92.95 | **89.88** | 50.61 | 50.41 | 50.51 |
| HiLo (2025a) | 84.58 | 87.98 | 86.25 | 76.28 | 84.06 | 79.98 | 50.01 | 53.17 | 51.54 |
| M3HG (2025) | 82.12 | 86.65 | 84.32 | 80.86 | 78.21 | 79.51 | 52.51 | 49.44 | 50.93 |
| AHMRC (2025b) | 85.83 | 89.18 | 87.47 | 70.35 | 86.96 | 77.78 | 54.30 | 52.88 | 53.58 |
| MTML (2026) | 85.82 | 89.12 | 87.44 | 75.46 | 85.71 | 80.26 | 51.12 | 53.12 | 52.10 |
| DEC-Debate (2026) | – | – | – | – | – | – | 50.18 | 50.54 | 50.36 |
| **CGET-SRR (ours)** | 88.44 | 93.95 | **90.41** | 73.51 | 88.05 | 80.13 | 52.60 | 55.98 | **54.24** |

### MECAD

| Method | Emotion P | Emotion R | Emotion F1 | Cause P | Cause R | Cause F1 | Pair P | Pair R | Pair F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MulT (2019) | 47.62 | 53.48 | 50.38 | 58.90 | 54.77 | 56.76 | 38.42 | 41.35 | 39.83 |
| MMGCN (2021) | 49.89 | 52.33 | 51.08 | 53.14 | 56.33 | 54.69 | 34.23 | 37.64 | 35.85 |
| MM-DFN (2022a) | 45.39 | 54.04 | 49.34 | 56.51 | 54.24 | 55.35 | 33.86 | 39.52 | 36.47 |
| UniMSE (2022b) | 53.12 | 49.64 | 51.32 | 56.56 | 59.14 | 57.82 | 38.60 | 43.79 | 41.03 |
| MECPE-2steps (2023) | 59.73 | 55.75 | 57.67 | 68.68 | 62.88 | 65.65 | 40.17 | 45.66 | 42.74 |
| GA2MIF (2024) | 50.59 | 54.43 | 52.44 | 64.98 | 61.76 | 63.33 | 42.15 | 43.64 | 42.88 |
| UniMEEC (2024) | 60.73 | 65.45 | 63.00 | 68.11 | 65.79 | 66.93 | 44.33 | 49.12 | 46.60 |
| GPT-4o (2024) | 71.41 | 63.69 | 67.33 | 65.03 | 69.26 | 67.08 | 39.68 | 41.77 | 40.70 |
| HiLo (2025a) | 58.66 | 66.54 | 62.35 | 64.65 | 75.88 | 69.82 | 44.31 | 53.64 | 48.53 |
| M3HG (2025) | 66.26 | 73.03 | 69.48 | 62.42 | 72.54 | 67.10 | 52.42 | 47.12 | 49.63 |
| MTML (2026) | 68.93 | 71.04 | 69.97 | 65.49 | 78.35 | 71.35 | 50.64 | 48.79 | 49.70 |
| RPCL (2026) | 72.97 | 52.95 | 61.37 | 62.57 | 78.12 | 69.47 | 40.95 | 73.09 | 52.49 |
| MRER (2027) | 69.69 | 73.43 | 71.51 | 67.93 | 77.12 | 72.23 | 49.96 | 52.23 | 51.07 |
| **CGET-SRR (ours)** | 75.72 | 77.80 | **76.75** | 68.46 | 87.13 | **74.48** | 47.45 | 63.03 | **54.14** |
## Environment and Installation

Use Linux with a CUDA-capable GPU. The source and target training stages run in separate Python processes. The dependency versions below are specified in the supplied [environment definition](source_pretrain/environment.yml).

| Dependency | Version |
| --- | --- |
| Python | 3.8 |
| PyTorch | 1.13.1 |
| PyTorch CUDA runtime | 11.7 |
| Transformers | 4.30.2 |
| NumPy | 1.23.4 |
| pandas | 1.5.1 |
| scikit-learn | 1.1.3 |
| PyYAML | 6.0 |
| spaCy | 3.4.2 |
| tqdm | 4.64.1 |
| loguru | 0.6.0 |
| attrdict | 2.0.1 |

Open a terminal in the ECF implementation directory (the directory containing `run_ablation.py` and `source_pretrain/`). Create and activate the environment with Conda. Use a GPU driver and CUDA-enabled PyTorch build compatible with your hardware.
