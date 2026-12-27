# Source-domain training

The supported entry point is `train_ablation_source.py`, invoked by the top-level `run_ablation.py` / `run_parallel.py` workflow. All three source arms are trained anew. No trained source weights or preprocessed source examples are included.

Use the top-level README to prepare locally obtained ECDaily and ECF inputs with `prepare_source_data.py`. The preprocessing code performs overlap filtering, tokenization, span mapping, and calculation of source class weights. The resulting JSONL files and cleaning audit remain local and are excluded from version control. The runner records fingerprints of those local inputs when preparing a new run.

`run_experiment.py` contains only shared training and evaluation helpers. It is not a standalone historical experiment launcher. Source-specific synthetic tests operate on generated toy tensors, not on actual dataset examples.

The source and target packages have separate `src/` namespaces. The top-level runner launches source training in a separate process to avoid namespace collisions.
