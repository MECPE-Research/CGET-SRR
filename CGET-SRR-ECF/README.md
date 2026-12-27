# CGET-SRR

**Cross-Granularity Evidence Transfer and Set-Aware Relation Refinement for Multimodal Emotion-Cause Pair Extraction in Conversations**

This anonymous code release implements the ECF all-modality (text, audio, vision) training and ablation pipeline. It provides the three integrated mechanisms, source-domain preparation, target training, relation refinement, validation replay, and test evaluation.

The repository is a **code-only** release. It contains no private experiment results, run-specific random seeds, saved checkpoints, preprocessing caches, dataset files, extracted features, prediction payloads, or logs. Users must obtain the authorized inputs and specify their own random seeds to run the experiments. The code does not assert that a new independently configured run will reproduce any particular previously reported numerical result.

## 1. Model and code structure

| Component | Implementation |
| --- | --- |
| Task-specific queries | `src/query_module.py`, `src/proposal_model.py`, `presets.py` |
| Cross-granularity evidence transfer | `source_pretrain/src/network.py`, `src/cetl_evidence.py`, `src/coupled_evidence.py` |
| Source-domain training | `source_pretrain/prepare_source_data.py`, `source_pretrain/train_ablation_source.py`, `source_pretrain/source_train.py` |
| Set-aware relation refinement | `src/qpsv_model.py`, `src/query_set_verifier.py`, `qpsv_presets.py` |
| Evaluation | `src/metrics.py`, `src/qpsv_audit.py` |
| Experiment configuration and validation | `ablation_matrix.json`, `input_schema.json`, `ablation_protocol.py` |
| Entry points | `run_ablation.py`, `run_parallel.py`, `launch_ablation.sh` |

The integrated workflow starts from local BERT weights, trains source-domain evidence models, transfers appropriate encoder and evidence parameters to the target model, and trains a relation refinement head on the frozen target model. The unrefined prediction path is retained for comparison.

The supported scope is ECF with all three modalities and the configurations in the ablation matrix. ConvECPE, MECAD, separate modality combinations, and independent appendix diagnostic experiments are not part of this release.

## 2. Environment

Use Linux with a CUDA-capable GPU. Source and target training are executed in separate Python processes. Python 3.8, PyTorch 1.13.1 and Transformers 4.30.2 are the reference software versions. A CUDA-enabled environment definition is supplied in `source_pretrain/environment.yml`; select a CUDA-compatible PyTorch build for the available GPU/driver.

```bash
conda env create -f source_pretrain/environment.yml
conda activate cget-srr-ecf
```

A GPU with approximately 24 GiB VRAM is recommended for the supplied batch size. GPU scheduling uses one independently trained job per physical GPU, not distributed data parallel training. Plan sufficient disk space for generated checkpoints. A multi-run configuration can require several tens of GiB; the preparation script performs a conservative capacity check. Inspect GPU and disk availability before launching.

```bash
nvidia-smi
df -h .
```

## 3. Obtain authorized inputs

Acquire ECF, ECDaily, the compatible ECF preprocessing/features, and BERT-base-cased through their original authorized releases. The repository does not redistribute any dataset, split, dialogue, transcript, media, feature, or pretrained model file. Consult the relevant upstream terms before downloading, using, or redistributing assets.

Set local paths to the files you have obtained. All variables below are supplied by the reproducer, not paths associated with any previous run.

```bash
read -r -p 'ECF data directory: ' ECF_DIR
read -r -p 'BERT model directory: ' BERT_DIR
read -r -p 'ECDaily release ZIP: ' ECDAILY_ZIP
```

The expected ECF input directory contains these file **names**:

```text
train.txt
valid.txt
test.txt
audio_embedding_6373.npy
video_embedding_4096.npy
video_id_mapping.npy
```

Use the split and feature files compatible with the original ECF data loader; the code is not a general-purpose converter from raw audiovisual media. Refer to `src/loader.py` for the dialogue format and feature lookup convention. Text records include dialogue identifiers, utterance counts, cause-pair annotations, and utterance lines with speaker, emotion and text fields. Feature dimensionality must match the configuration (audio 6373, visual 4096).

The local BERT model directory must have the six resources listed under `bert_files` in `input_schema.json`, including tokenizer resources and the compatible model weight files. Separate additional files from the model directory with the helper:

```bash
python tools/prepare_bert.py --bert-dir "$BERT_DIR"
```

The helper creates a local symlink view under `local_inputs/bert-base-cased/`; it does not copy or publish model weights. The local training runner uses offline Transformers loading.

### Source-domain preparation

Generate source-domain tokenized data locally:

```bash
python source_pretrain/prepare_source_data.py \
  --ecdaily-zip "$ECDAILY_ZIP" \
  --data-dir "$ECF_DIR" \
  --bert-dir local_inputs/bert-base-cased \
  --output local_inputs/source_data
```

The source corpus preparation removes exact and near-duplicate overlaps with held-out source records and ECF text, filters conflicting duplicate groups, tokenizes at WordPiece level, maps annotated spans and derives class weights using training-split counts. ECF held-out text participates in overlap exclusion, not training supervision. The target speaker dictionary is built using speaker identities from the ECF splits, consistent with the implemented transductive protocol. Do not describe this as an entirely unseen-speaker evaluation.

Generated source JSONL files and the cleaning audit are local data and must not be committed. If using a separately prepared source directory, it must contain compatible `train.jsonl`, `valid.jsonl` and `cleaning_audit.json` files. The preparation script refuses to overwrite an existing output directory.

## 4. Configure a new run

Choose a new run name, target-domain random seed list and one source-domain random seed. The actual numeric seed values are deliberately not provided. The source seed is shared across the three source arms. Record the selected seeds privately if you want to repeat your own run.

```bash
read -r -p 'New run name: ' RUN
read -r -p 'Target seeds (comma-separated integers): ' TARGET_SEEDS
read -r -p 'Source seed (integer): ' SOURCE_SEED
read -r -p 'Idle physical GPU indices (comma-separated): ' GPUS

CUDA_VISIBLE_DEVICES="${GPUS%%,*}" python -u run_ablation.py prepare "$RUN" \
  --seeds "$TARGET_SEEDS" \
  --source-seed "$SOURCE_SEED" \
  --data-dir "$ECF_DIR" \
  --bert-dir local_inputs/bert-base-cased \
  --source-dir local_inputs/source_data
```

The runner creates a **local** immutable plan containing fingerprints of the locally supplied inputs, the selected training configuration, software versions and seed choices. It does not compare against a distributed historical fingerprint inventory. The plan ensures inputs and code have not changed during the new experiment. Never edit an existing plan to resume a changed experiment; use a fresh run name.

The configuration uses the `q_nt_cos` target preset, `edit` refinement preset and the ablation matrix. The source model uses 2400 updates and a batch size of 4. The target model and relation refinement head each use 20 epochs, with target batch size 4, evidence dimension 128, refinement window 6 and refinement hidden dimension 96. Other optimization and architecture details are in the configuration and preset files. The release does not contain historic class-weight vectors; weights are read from locally generated source preprocessing metadata.

## 5. Run training and validation

First complete a GPU smoke test (not a formal model performance evaluation):

```bash
bash launch_ablation.sh "$RUN" "${GPUS%%,*}" smoke
```

The smoke test checks source and target computations, gradient flow and tensor dimensions. When it completes successfully, the scheduler can display its task graph without accessing the dataset or GPU:

```bash
python run_parallel.py train-valid "$RUN" --dry-run --seeds "$TARGET_SEEDS"
```

Launch formal training on the selected idle GPUs:

```bash
mkdir -p logs
nohup python -u run_parallel.py train-valid "$RUN" --gpus "$GPUS" \
  > "logs/${RUN}_valid.log" 2>&1 &
```

Monitor local progress:

```bash
tail -f "logs/${RUN}_valid.log"
python -u run_ablation.py status "$RUN"
```

For each target seed, the run trains 12 target models and 13 refinement heads. Three source arms are trained once. The model is selected by maximum validation Pair F1, breaking ties in favor of the earliest epoch. Independently replayed validation predictions must match before the test stage is permitted. The scheduler enforces stage dependencies and checks GPU availability. With a single GPU, jobs execute sequentially.

Wait for `ALL COMPLETE train-valid`. If a worker fails, inspect the local log; do not delete or overwrite completed checkpoints. The scheduler stops queuing new jobs on a worker failure. Only genuinely incomplete, unlocked jobs can be preserved with the `recover` subcommand (see `python run_ablation.py recover --help`).

## 6. Lock and evaluate test checkpoints

Freeze all validation-selected checkpoints before test evaluation:

```bash
bash launch_ablation.sh "$RUN" "${GPUS%%,*}" seal-test
nohup python -u run_parallel.py test "$RUN" --gpus "$GPUS" \
  > "logs/${RUN}_test.log" 2>&1 &
tail -f "logs/${RUN}_test.log"
```

The test stage evaluates all 14 configurations for every target seed. No further training or checkpoint selection is permitted after sealing.

After `ALL COMPLETE test`, inspect the newly generated local CSVs under `runs/$RUN/`:

| Output | Purpose |
| --- | --- |
| `test_results_by_seed.csv` | Individual seed-level metrics and selected epochs |
| `test_summary.csv` | Mean and sample standard deviation for each configuration |
| `test_paper_table.csv` | Main-ablation Pair metrics |
| `test_role_table.csv` | individual-query ablation metrics |

```bash
cat "runs/${RUN}/test_summary.csv"
```

These files, checkpoint receipts, private plans, logs and detailed per-dialogue predictions are generated only by the reproducer. All remain local. The runner intentionally does not create an automatic analysis archive containing private run metadata.

## 7. Ablation configurations

| ID | Configuration |
| --- | --- |
| M0 | Complete model |
| M1 | Shared two queries (code: `w/o Four-Role Queries`) |
| M2 | Without fine-grained modeling |
| M3 | Without explicit span supervision |
| M4 | Without source-domain transfer |
| M7 | Without implicit evidence transfer |
| M8 | Without evidence-head decoupling |
| M5 | Without set interaction |
| M6 | Without cross-granularity coupling |
| D0 | Without relation refinement |
| R1 | Without emotion query |
| R2 | Without cause query |
| R3 | Without emotion-to-cause query |
| R4 | Without cause-to-emotion query |

The exact switches, mother-model dependencies and transfer modes are specified in `ablation_matrix.json`. M0, M5 and D0 share the same initial mother model and predictions for a given target seed; D0 is not a separately trained full model. M1 uses dual shared queries. The individual query ablations replace the specified query role according to the corresponding configuration.

## 8. Evaluation conventions

Emotion and cause extraction report binary utterance-level precision, recall and F1; emotion extraction treats emotional utterances as positive and neutral utterances as negative. Pair extraction reports precision, recall and F1 over sets of untyped emotion–cause pairs. The additional six emotion-category scores evaluate emotion-labeled pairs rather than utterance classification. Avg.6 and Avg.4 are weighted by gold support; Avg.4 includes anger, joy, sadness and surprise.

All scores are expressed as percentages; deltas are percentage points. Means and sample standard deviations are computed independently across target seeds. The F1 mean is the average of individual F1 values, not necessarily the harmonic mean of the averaged precision and averaged recall.

## 9. Validation and release hygiene

The code includes synthetic tests for tensor computation, ablation interfaces, selective parameter transfer and validation/test protocol checks. These fixtures contain only constructed examples and toy RNG constants; they do not disclose an actual experimental seed. After setting up the required environment, the integrated synthetic test can be run from the repository root:

```bash
python tests/test_unified_ablation.py
```

Static syntax checks and scheduler dry runs were performed for this code-only release. The sanitized runner has not been retrained or evaluated on the actual ECF and ECDaily inputs in the packaging environment. Because historical input fingerprints, checkpoints and run-specific seed values were intentionally excluded, this package enables independent runs but does not provide a bit-for-bit historical artifact comparison.

The repository's `.gitignore` excludes private generated inputs and artifacts, including pickle caches, weights, logs, CSV results and plans. Before committing, inspect the staged file list. Do not upload local input directories, experiment outputs, temporary archives, generated preprocessing metadata, or checkpoints. A local release check is provided:

```bash
python tools/check_release.py
```

This check is intended for a clean release copy before publishing; run it on a source-only checkout, not your private training directory.

The supplied implementation incorporates upstream model and data-processing components. Obtain the necessary rights/licenses for upstream materials before redistribution. This archive assigns no new license to third-party code or data.
