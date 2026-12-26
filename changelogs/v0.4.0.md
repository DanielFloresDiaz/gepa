# Changelog

## [0.4.0] - 2026-12-26

This release syncs the fork with upstream `gepa-ai/gepa`, adding pluggable `optimize_anything` engines, batch-based parallel proposals, `ReflectionLM` / ComBEE reflection, the LangChain adapter, agent-readable state exports, and split-namespaced evaluation caching while keeping full backward compatibility with Brawler's GEPA integration.

**Optimization engine and reflection:**

* Added the `ReflectionLM` protocol (`reflection_strategy` on `optimize()` and `ReflectionConfig`) and `ComBEEReflectionLM` for parallel map-reduce reflection over large feedback batches.
* Added batch-based proposal sampling (`SingleMutationSampling`, `SameParentSampling`, `IndependentSampling`, `PxNSampling`) and selection (`AllImprovements`, `BestImprovement`, `TopKImprovements`) strategies, plus optional `adapter.batch_evaluate(..., capture_traces=...)` support alongside the existing thread-pool `num_parallel_proposals` mode.
* Added an optional keyword-only `reflective_dataset_enricher` hook on `optimize()` and `ReflectionConfig` to augment reflective datasets before proposal.
* Namespaced evaluation-cache keys by `(candidate, split, example_id)` (`train` vs `val`) so distinct validation sets never reuse trainset rollouts at the same positional index; legacy unsplit cache entries are dropped on load.
* Added opt-in `write_agent_state=True` (with automatic `ReflectiveDatasetDumpCallback`) to export per-iteration directories (`iterations/<id>/`) and Pareto frontier files alongside `gepa_state.bin`.
* Skipped redundant seed validation evaluation when resuming from an existing `run_dir` (and full-eval-and-add when resuming with a new `seed_candidate`), rejected checkpoints from newer schema versions with an upgrade hint, detached `GEPAResult.from_state()` snapshots from live state, and fixed negative-score ancestor sampling, deep ancestry traversal, duplicate merge skipping, monotonic timeout checks, and code-fence parsing.

**`optimize_anything` and API surface:**

* Upgraded `gepa.optimize_anything` to an engine-pluggable architecture (`Task`, `OptimizeAnythingConfig`, `Engine`, `EvalServer`, `BudgetTracker`, `GepaEngine`, `BestOfNEngine`, `AutoResearchEngine`, `MetaHarnessEngine`, ensemble helpers, and `batch_evaluator` / `test_set` support) unified on `GEPAResult` (`best_score`, `total_evals`, `eval_log`, `metadata`), while keeping `GEPAConfig` and legacy launcher symbols re-exported from `gepa.gepa_launcher`.
* Preserved v0.1.4 positional argument ordering on `optimize()` and `EngineConfig`; fork-specific arguments (`component_selector`, `custom_component_proposer`, `num_parallel_proposals`) remain available as keyword arguments.
* Extended `ProposalEndEvent` with optional `metadata` for multi-call reflection diagnostics and `ReflectiveDatasetBuiltEvent` with `iteration_id`.

**Adapters and packaging:**

* Added `LangChainAdapter` and the `gepa[langchain]` optional extra.
* Added `tenacity>=8.0.0` to `full` and `confidence` extras and excluded incomplete `litellm` wheel releases; added `psutil>=5.9.0` to `test` extra and fixed MCP stdio notification handling.
