# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

import json
import os
import traceback
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Generic, Literal, cast

from gepa.core.adapter import (
    CandidateT,
    DataInst,
    GEPAAdapter,
    RolloutOutput,
    Trajectory,
    invoke_batch_evaluate,
    reported_metric_calls,
)
from gepa.core.callbacks import (
    BudgetUpdatedEvent,
    CandidateAcceptedEvent,
    CandidateRejectedEvent,
    ErrorEvent,
    FullEvaluationStartEvent,
    GEPACallback,
    IterationEndEvent,
    IterationStartEvent,
    MergeAcceptedEvent,
    MergeAttemptedEvent,
    MergeRejectedEvent,
    OptimizationEndEvent,
    OptimizationStartEvent,
    ParetoFrontUpdatedEvent,
    StateSavedEvent,
    ValsetEvaluatedEvent,
    notify_callbacks,
)
from gepa.core.data_loader import DataId, DataLoader, ensure_loader
from gepa.core.state import (
    SEED_ACCEPTANCE_SCORE,
    SEED_ITERATION_ID,
    TRAINSET_CACHE_SPLIT,
    VALSET_CACHE_SPLIT,
    EvaluationCache,
    FrontierType,
    GEPAState,
    ValsetEvaluation,
    initialize_gepa_state,
    new_iteration_id,
)
from gepa.gepa_utils import json_default, try_json_serialize
from gepa.logging.experiment_tracker import ExperimentTracker
from gepa.logging.logger import LoggerProtocol
from gepa.logging.utils import log_detailed_metrics_after_discovering_new_program
from gepa.proposer.base import CandidateProposal, SubsampleEvaluation
from gepa.proposer.merge import MergeProposer
from gepa.proposer.reflective_mutation.reflective_mutation import (
    ProposalOutput,
    ReflectiveMutationProposer,
)
from gepa.strategies.acceptance import (
    AcceptanceCriterion,
    ImprovementOrEqualAcceptance,
    StrictImprovementAcceptance,
    mean_improvement,
)
from gepa.strategies.eval_policy import EvaluationPolicy, FullEvaluationPolicy
from gepa.strategies.proposal_sampling import SingleMutationSampling
from gepa.strategies.proposal_selection import AllImprovements, SelectionStrategy
from gepa.utils import StopperProtocol

# Import tqdm for progress bar functionality
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


def _record_proposal_evals(trace_entry: dict, proposal: "CandidateProposal") -> None:
    """Capture evaluation side_info from a proposal into the iteration trace.

    This records the subsample evaluation data (scores, outputs, trajectories/
    side_info) for both the parent and the child candidate so that agents
    reading ``gepa_state.json`` have the feedback needed to propose better
    candidates.
    """
    if proposal.eval_before is not None:
        eb = proposal.eval_before
        trace_entry["eval_before"] = {
            "scores": eb.scores,
            "outputs": try_json_serialize(eb.outputs),
            "objective_scores": eb.objective_scores,
            "trajectories": try_json_serialize(eb.trajectories),
        }
    if proposal.eval_after is not None:
        ea = proposal.eval_after
        trace_entry["eval_after"] = {
            "scores": ea.scores,
            "outputs": try_json_serialize(ea.outputs),
            "objective_scores": ea.objective_scores,
            "trajectories": try_json_serialize(ea.trajectories),
        }


class _MemoizedAcceptance:
    """Wraps an AcceptanceCriterion so each proposal is judged EXACTLY once per
    engine batch, no matter how many times the selection strategy and the
    engine's rejection classification consult it. Stateful or stochastic
    criteria therefore see one call per proposal (the pre-#329 contract) and
    verdicts stay consistent between selection and rejection reporting."""

    def __init__(self, criterion: AcceptanceCriterion):
        self._criterion = criterion
        self._verdicts: dict[int, bool] = {}

    def should_accept(self, proposal: CandidateProposal, state: GEPAState[Any, Any, Any]) -> bool:
        key = id(proposal)
        if key not in self._verdicts:
            self._verdicts[key] = self._criterion.should_accept(proposal, state)
        return self._verdicts[key]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._criterion, name)


class GEPAEngine(Generic[DataId, DataInst, Trajectory, RolloutOutput, CandidateT]):
    """Orchestrates the optimization loop using pluggable candidate proposers.

    ``valset_cache_split`` is derived here and is the single authority for the evaluation-cache
    namespace used on valset reads and writes. If this engine's valset loader is the same object
    as the reflective proposer's ``trainset`` loader, minibatch and valset share
    ``TRAINSET_CACHE_SPLIT``; otherwise valset uses ``VALSET_CACHE_SPLIT``. A ``MergeProposer``,
    if present, is synced to the same value so it cannot silently re-run or mis-read valset
    rollouts. Callers should pass the same loader instance they gave the proposer when the two
    id spaces are genuinely the same; wrapping the same list twice produces two loaders and
    isolates the cache (extra evals, never a wrongly shared one).
    """

    def __init__(
        self,
        adapter: GEPAAdapter[DataInst, Trajectory, RolloutOutput, CandidateT],
        run_dir: str | None,
        valset: list[DataInst] | DataLoader[DataId, DataInst] | None,
        seed_candidate: dict[str, CandidateT],
        # Controls
        perfect_score: float | None,
        seed: int,
        # Strategies and helpers
        reflective_proposer: ReflectiveMutationProposer,
        merge_proposer: MergeProposer | None,
        frontier_type: FrontierType,
        # Logging
        logger: LoggerProtocol,
        experiment_tracker: ExperimentTracker,
        # Callbacks
        callbacks: list[GEPACallback] | None = None,
        # Optional parameters
        track_best_outputs: bool = False,
        display_progress_bar: bool = False,
        raise_on_exception: bool = True,
        use_cloudpickle: bool = False,
        write_agent_state: bool = False,
        # Budget and Stop Condition
        stop_callback: StopperProtocol | None = None,
        val_evaluation_policy: EvaluationPolicy[DataId, DataInst] | None = None,
        # Acceptance criterion + selection strategy for reflective mutation proposals
        acceptance_criterion: AcceptanceCriterion | None = None,
        selection_strategy: SelectionStrategy | None = None,
        # Evaluation caching (stored in state, passed here for initialization)
        evaluation_cache: EvaluationCache[RolloutOutput, DataId, CandidateT] | None = None,
        # Parallel proposals (thread-pool workers per iteration)
        num_parallel_proposals: int = 1,
    ):
        if num_parallel_proposals < 1:
            raise ValueError(f"num_parallel_proposals must be >= 1, got {num_parallel_proposals}")
        sampling = getattr(reflective_proposer, "sampling_strategy", None)
        if num_parallel_proposals > 1 and sampling is not None and not isinstance(sampling, SingleMutationSampling):
            raise ValueError(
                "Cannot combine num_parallel_proposals > 1 with a custom sampling_strategy. "
                "Use either num_parallel_proposals or sampling_strategy."
            )

        self.logger = logger
        self.run_dir = run_dir
        self.callbacks = callbacks

        # Graceful stopping mechanism
        self._stop_requested = False

        # Set up stopping mechanism
        self.stop_callback = stop_callback
        self.adapter = adapter

        # Store cache reference for state initialization (actual cache lives in GEPAState)
        self._initial_evaluation_cache = evaluation_cache

        def evaluator(
            batch: list[DataInst], program: dict[str, CandidateT]
        ) -> tuple[list[RolloutOutput], list[float], Sequence[dict[str, float]] | None, int]:
            eval_result = adapter.evaluate(batch, program, capture_traces=False)
            return (
                eval_result.outputs,
                eval_result.scores,
                eval_result.objective_scores,
                reported_metric_calls(eval_result.num_metric_calls, len(batch)),
            )

        self.evaluator = evaluator

        self.valset = ensure_loader(valset) if valset is not None else None
        self.valset_cache_split = (
            TRAINSET_CACHE_SPLIT
            if self.valset is not None and self.valset is getattr(reflective_proposer, "trainset", None)
            else VALSET_CACHE_SPLIT
        )
        self.seed_candidate = seed_candidate

        self.perfect_score = perfect_score
        self.seed = seed
        self.experiment_tracker = experiment_tracker

        self.reflective_proposer = reflective_proposer
        self.merge_proposer = merge_proposer
        self.frontier_type: FrontierType = frontier_type

        # Merge scheduling flags (mirroring previous behavior)
        if self.merge_proposer is not None:
            self.merge_proposer.last_iter_found_new_program = False
            self.merge_proposer.valset_cache_split = self.valset_cache_split

        self.acceptance_criterion: AcceptanceCriterion = acceptance_criterion or StrictImprovementAcceptance()
        self.selection_strategy: SelectionStrategy = selection_strategy or AllImprovements()
        self.num_parallel_proposals = num_parallel_proposals
        self.track_best_outputs = track_best_outputs
        self.display_progress_bar = display_progress_bar
        self.use_cloudpickle = use_cloudpickle
        self.write_agent_state = write_agent_state

        self.raise_on_exception = raise_on_exception
        self.val_evaluation_policy: EvaluationPolicy[DataId, DataInst] = (
            val_evaluation_policy if val_evaluation_policy is not None else FullEvaluationPolicy()
        )

    def _sync_adapter_state_to_state(self, state: GEPAState[Any, Any, Any]) -> None:
        """Snapshot adapter state into GEPAState before saving.

        No-op if the adapter does not implement ``get_adapter_state``.
        Makes a shallow copy to avoid mutations between snapshot and save.
        """
        getter = getattr(self.adapter, "get_adapter_state", None)
        if getter is not None:
            state.adapter_state = dict(getter())

    def _sync_state_to_adapter(self, state: GEPAState[Any, Any, Any]) -> None:
        """Restore persisted adapter state into the adapter after loading.

        No-op if the adapter does not implement ``set_adapter_state``.
        """
        setter = getattr(self.adapter, "set_adapter_state", None)
        if setter is not None:
            setter(state.adapter_state)

    def _write_agent_iteration_files(
        self,
        iteration_id: str,
        valset_evaluation: ValsetEvaluation[RolloutOutput, DataId],
    ) -> None:
        """Write per-val_id outputs/trajectories for an iteration's full valset eval.

        Called only when ``write_agent_state`` is enabled and ``run_dir`` is
        set. Produces ``iterations/<iter_id>/outputs/<val_id>.json`` and, when
        the valset evaluation captured them,
        ``iterations/<iter_id>/trajectories/<val_id>.json``. The iteration id is
        ``SEED_ITERATION_ID`` for the seed and the proposal's random
        ``iteration_id`` for accepted loop proposals (the same anchor
        ``GEPAState._save_agent_directory`` uses).
        """
        if not self.write_agent_state or self.run_dir is None:
            return
        base = os.path.join(self.run_dir, "iterations", iteration_id)
        outputs = valset_evaluation.outputs_by_val_id or {}
        if outputs:
            out_dir = os.path.join(base, "outputs")
            os.makedirs(out_dir, exist_ok=True)
            for val_id, output in outputs.items():
                path = os.path.join(out_dir, f"{val_id}.json")
                with open(path, "w") as f:
                    json.dump(try_json_serialize(output), f, indent=2, default=json_default)
        trajectories = valset_evaluation.trajectories_by_val_id or {}
        if trajectories:
            traj_dir = os.path.join(base, "trajectories")
            os.makedirs(traj_dir, exist_ok=True)
            for val_id, traj in trajectories.items():
                path = os.path.join(traj_dir, f"{val_id}.json")
                with open(path, "w") as f:
                    json.dump(try_json_serialize(traj), f, indent=2, default=json_default)

    def _evaluate_programs_on_valset(
        self,
        programs: list[dict[str, CandidateT]],
        state: GEPAState[RolloutOutput, DataId, CandidateT],
    ) -> list[tuple[ValsetEvaluation[RolloutOutput, DataId], int]]:
        """Evaluate candidates on the valset, read-only, via ``adapter.batch_evaluate``.

        Cache-miss examples across all candidates go out in one batched call, so
        parallelism (if any) is the adapter's. Honors the eval cache and
        ``val_evaluation_policy``. Returns each evaluation with its metric-call
        count (cache misses); the budget is incremented later in
        :meth:`_add_evaluated_program`, not here.
        """
        valset = self.valset
        assert valset is not None
        cache = state.evaluation_cache

        # When write_agent_state is on, bypass the cache so we can capture
        # trajectories (which the cache does not store).
        if self.write_agent_state:
            traced_results: list[tuple[ValsetEvaluation[RolloutOutput, DataId], int]] = []
            for program in programs:
                val_ids = list(self.val_evaluation_policy.get_eval_batch(valset, state))
                eval_result = self.adapter.evaluate(valset.fetch(val_ids), program, capture_traces=True)
                outputs_by_val_idx = dict(zip(val_ids, eval_result.outputs, strict=False))
                scores_by_val_idx = dict(zip(val_ids, eval_result.scores, strict=False))
                objective_by_val_idx = (
                    dict(zip(val_ids, eval_result.objective_scores, strict=False))
                    if eval_result.objective_scores is not None
                    else None
                )
                trajectories_by_val_idx = (
                    dict(zip(val_ids, eval_result.trajectories, strict=False))
                    if eval_result.trajectories is not None
                    else None
                )
                traced_results.append(
                    (
                        ValsetEvaluation(
                            outputs_by_val_id=outputs_by_val_idx,
                            scores_by_val_id=scores_by_val_idx,
                            objective_scores_by_val_id=objective_by_val_idx,
                            trajectories_by_val_id=trajectories_by_val_idx,
                        ),
                        reported_metric_calls(eval_result.num_metric_calls, len(val_ids)),
                    )
                )
            return traced_results

        # 1) Per program: split the requested val examples into cached vs. to-evaluate.
        cached_per: list[dict[Any, Any]] = []
        todo_per: list[list[Any]] = []
        for program in programs:
            val_ids = list(self.val_evaluation_policy.get_eval_batch(valset, state))
            if cache is not None:
                cached, uncached = cache.get_batch(program, val_ids, split=self.valset_cache_split)
            else:
                cached, uncached = {}, val_ids
            cached_per.append(cached)
            todo_per.append(uncached)

        # 2) One adapter call over every (program, cache-miss examples) pair.
        eval_idxs = [i for i, todo in enumerate(todo_per) if todo]
        items = [(programs[i], valset.fetch(todo_per[i])) for i in eval_idxs]
        fresh = invoke_batch_evaluate(self.adapter, items, capture_traces=False) if items else []
        fresh_by_idx = dict(zip(eval_idxs, fresh, strict=True))

        # 3) Merge cached + fresh per program, repopulating the cache.
        results: list[tuple[ValsetEvaluation[RolloutOutput, DataId], int]] = []
        for i, program in enumerate(programs):
            outputs_by: dict[Any, Any] = {}
            scores_by: dict[Any, float] = {}
            objective_by: dict[Any, Any] | None = None
            for eid, entry in cached_per[i].items():
                outputs_by[eid] = entry.output
                scores_by[eid] = entry.score
                if entry.objective_scores is not None:
                    objective_by = objective_by or {}
                    objective_by[eid] = entry.objective_scores

            uncached = todo_per[i]
            num_calls = 0
            if uncached:
                eb = fresh_by_idx[i]
                num_calls = reported_metric_calls(eb.num_metric_calls, len(uncached))
                obj = list(eb.objective_scores) if eb.objective_scores else None
                for j, eid in enumerate(uncached):
                    outputs_by[eid] = eb.outputs[j]
                    scores_by[eid] = eb.scores[j]
                    if obj is not None:
                        objective_by = objective_by or {}
                        objective_by[eid] = obj[j]
                if cache is not None:
                    cache.put_batch(program, uncached, eb.outputs, eb.scores, obj, split=self.valset_cache_split)

            results.append(
                (
                    ValsetEvaluation(
                        outputs_by_val_id=outputs_by,
                        scores_by_val_id=scores_by,
                        objective_scores_by_val_id=objective_by,
                    ),
                    num_calls,
                )
            )
        return results

    @staticmethod
    def _parent_indices(parent_program_idx: list[int]) -> list[int]:
        return list(parent_program_idx) if parent_program_idx else [0]

    @staticmethod
    def _mean_parent_acceptance_score(
        state: GEPAState[RolloutOutput, DataId, CandidateT],
        parent_indices: list[int],
    ) -> float:
        acc = state.prog_candidate_acceptance_scores
        return sum(acc[idx] for idx in parent_indices) / len(parent_indices)

    @staticmethod
    def _mean_scores_for_ids(score_dicts: list[dict[DataId, float]], aligned_ids: list[DataId]) -> list[float]:
        n = len(score_dicts)
        return [sum(scores[val_id] for scores in score_dicts) / n for val_id in aligned_ids]

    @staticmethod
    def _mean_objectives_for_ids(
        objective_dicts: list[dict[DataId, dict[str, float]]],
        aligned_ids: list[DataId],
    ) -> list[dict[str, float]]:
        n = len(objective_dicts)
        averaged: list[dict[str, float]] = []
        for val_id in aligned_ids:
            keys: set[str] = set()
            for objective_dict in objective_dicts:
                keys.update(objective_dict.get(val_id, {}).keys())
            averaged.append(
                {
                    key: sum(objective_dict.get(val_id, {}).get(key, 0.0) for objective_dict in objective_dicts) / n
                    for key in keys
                }
            )
        return averaged

    def _full_eval_proposal(
        self,
        state: GEPAState[RolloutOutput, DataId, CandidateT],
        parent_indices: list[int],
        child_eval: ValsetEvaluation[RolloutOutput, DataId],
        candidate: dict[str, CandidateT],
        parent_program_ids: list[int],
    ) -> CandidateProposal[DataId, CandidateT]:
        parent_score_dicts = [state.prog_candidate_per_example_scores[idx] for idx in parent_indices]
        aligned_ids = [
            val_id for val_id in child_eval.scores_by_val_id if all(val_id in scores for scores in parent_score_dicts)
        ]
        before_scores = self._mean_scores_for_ids(parent_score_dicts, aligned_ids)
        after_scores = [child_eval.scores_by_val_id[val_id] for val_id in aligned_ids]

        parent_objs = [state.prog_candidate_objective_subscores[idx] for idx in parent_indices]
        child_obj = child_eval.objective_scores_by_val_id
        before_obj: list[dict[str, float]] | None = None
        after_obj: list[dict[str, float]] | None = None
        if child_obj is not None:
            present_objs: list[dict[DataId, dict[str, float]]] = []
            missing_parent_obj = False
            for parent_obj in parent_objs:
                if parent_obj is None:
                    missing_parent_obj = True
                    break
                present_objs.append(parent_obj)
            if not missing_parent_obj and present_objs:
                before_obj = self._mean_objectives_for_ids(present_objs, aligned_ids)
                after_obj = [child_obj.get(val_id, {}) for val_id in aligned_ids]

        return CandidateProposal(
            candidate=candidate,
            parent_program_ids=parent_program_ids,
            subsample_indices=aligned_ids,
            subsample_scores_before=before_scores,
            subsample_scores_after=after_scores,
            eval_before=SubsampleEvaluation(scores=before_scores, outputs=[], objective_scores=before_obj),
            eval_after=SubsampleEvaluation(scores=after_scores, outputs=[], objective_scores=after_obj),
            tag="full_eval",
        )

    def _derived_per_example_acceptance_scores(
        self,
        state: GEPAState[RolloutOutput, DataId, CandidateT],
        parent_indices: list[int],
        child_raw: dict[DataId, float],
        deltas_by_id: dict[DataId, float],
    ) -> dict[DataId, float]:
        """Derive per-example acceptance scores for a newly evaluated child.

        For each ``val_id`` in ``child_raw``, the score is
        ``mean(parent_acc[val_id]) + deltas_by_id[val_id]`` when at least one
        parent has that id. Under the default full-valset evaluation policy every
        parent should cover all ids and the fallback branch should not run.

        When no parent has ``val_id`` (incremental or dynamic valset eval), the
        child-only id receives ``SEED_ACCEPTANCE_SCORE`` as a neutral 1.0
        baseline with no parent delta and no improvement term.
        """
        parent_subs_list = [state.prog_candidate_per_example_acceptance_scores[idx] for idx in parent_indices]
        derived: dict[DataId, float] = {}
        for val_id in child_raw:
            present = [subs[val_id] for subs in parent_subs_list if val_id in subs]
            if present:
                derived[val_id] = (sum(present) / len(present)) + deltas_by_id.get(val_id, 0.0)
            else:
                derived[val_id] = SEED_ACCEPTANCE_SCORE
        return derived

    def _run_full_eval_and_add(
        self,
        new_program: dict[str, CandidateT],
        state: GEPAState[RolloutOutput, DataId, CandidateT],
        parent_program_idx: list[int],
        *,
        iteration: int | None = None,
        source: Literal["reflective", "merge"] = "reflective",
        iteration_id: str | None = None,
    ) -> tuple[int, int]:
        """Evaluate an accepted candidate on the valset and add it to the pool.

        ``iteration`` is the iteration that produced the candidate (default: the
        current one). With parallel proposals it can be earlier than ``state.i + 1``,
        so callbacks attribute the evaluation to the right iteration.
        """
        iteration = state.i + 1 if iteration is None else iteration
        notify_callbacks(
            self.callbacks,
            "on_full_evaluation_start",
            FullEvaluationStartEvent(iteration=iteration, parent_ids=parent_program_idx, source=source),
        )
        valset_evaluation, num_actual_evals = self._evaluate_programs_on_valset([new_program], state)[0]
        return self._add_evaluated_program(
            new_program,
            state,
            parent_program_idx,
            valset_evaluation,
            num_actual_evals,
            iteration=iteration,
            iteration_id=iteration_id,
        )

    def _add_evaluated_program(
        self,
        new_program: dict[str, CandidateT],
        state: GEPAState[RolloutOutput, DataId, CandidateT],
        parent_program_idx: list[int],
        valset_evaluation: ValsetEvaluation[RolloutOutput, DataId],
        num_actual_evals: int,
        *,
        iteration: int | None = None,
        iteration_id: str | None = None,
    ) -> tuple[int, int]:
        """Add an already-evaluated candidate to the pool. Must run sequentially.

        Snapshots the discovery budget before incrementing so candidates,
        processed in order, record the same ``num_metric_calls_by_discovery``
        as the serial path.

        ``iteration_id`` is the on-disk anchor for the proposal being
        processed — the random id stamped on its trace entry at slot
        creation. Defaults to the current slot's id so merge and other
        callers that don't thread it through still land in the right
        iteration directory.
        """
        iteration = state.i + 1 if iteration is None else iteration
        if iteration_id is None:
            iteration_id = state.current_iteration_id() if state.full_program_trace else new_iteration_id()
        num_metric_calls_by_discovery = state.total_num_evals
        state.increment_evals(num_actual_evals)
        state.num_full_ds_evals += 1

        parent_indices = self._parent_indices(parent_program_idx)
        full_proposal = self._full_eval_proposal(
            state, parent_indices, valset_evaluation, new_program, parent_program_idx
        )
        deltas = self.acceptance_criterion.improvement(full_proposal, state)
        acceptance_score = self._mean_parent_acceptance_score(state, parent_indices) + mean_improvement(deltas)
        per_example_acceptance_scores = self._derived_per_example_acceptance_scores(
            state, parent_indices, valset_evaluation.scores_by_val_id, deltas
        )

        # Snapshot Pareto front before update
        front_before = state.get_pareto_front_mapping()
        candidates_before: set[int] = set()
        for program_set in front_before.values():
            candidates_before.update(program_set)

        new_program_idx = state.update_state_with_new_program(
            parent_program_idx=parent_program_idx,
            new_program=new_program,
            valset_evaluation=valset_evaluation,
            run_dir=self.run_dir,
            num_metric_calls_by_discovery_of_new_program=num_metric_calls_by_discovery,
            acceptance_score=acceptance_score,
            per_example_acceptance_scores=per_example_acceptance_scores,
            iteration_id=iteration_id,
        )

        # ``iteration_id`` is the on-disk anchor (the same one
        # ``GEPAState._save_agent_directory`` writes the proposal dir under).
        self._write_agent_iteration_files(iteration_id, valset_evaluation)

        # Compute best program immediately after state update (before callbacks)
        # to ensure is_best_program reflects the updated Pareto front
        valset_score = self.val_evaluation_policy.get_valset_score(new_program_idx, state)
        linear_pareto_front_program_idx = self.val_evaluation_policy.get_best_program(state)
        is_best_program = new_program_idx == linear_pareto_front_program_idx
        raw_aggregate, _ = state.get_program_average_val_subset(new_program_idx)

        # Snapshot Pareto front after update and notify callback
        front_after = state.get_pareto_front_mapping()
        candidates_after: set[int] = set()
        for program_set in front_after.values():
            candidates_after.update(program_set)

        new_front = sorted(candidates_after)
        displaced_candidates = sorted(candidates_before - candidates_after)

        notify_callbacks(
            self.callbacks,
            "on_pareto_front_updated",
            ParetoFrontUpdatedEvent(
                iteration=iteration,
                new_front=new_front,
                displaced_candidates=displaced_candidates,
            ),
        )

        if state.full_program_trace:
            state.full_program_trace[-1]["new_program_idx"] = new_program_idx
            state.full_program_trace[-1].setdefault("new_program_indices", []).append(new_program_idx)
            state.full_program_trace[-1]["evaluated_val_indices"] = sorted(valset_evaluation.scores_by_val_id.keys())

        if is_best_program:
            self.logger.log(
                f"Iteration {iteration}: Found a better program on the valset "
                f"(acceptance {acceptance_score}, raw aggregate {raw_aggregate})."
            )

        valset = self.valset
        assert valset is not None

        notify_callbacks(
            self.callbacks,
            "on_valset_evaluated",
            ValsetEvaluatedEvent(
                iteration=iteration,
                candidate_idx=new_program_idx,
                candidate=new_program,
                scores_by_val_id=dict(valset_evaluation.scores_by_val_id),
                average_score=valset_score,
                num_examples_evaluated=len(valset_evaluation.scores_by_val_id),
                total_valset_size=len(valset),
                parent_ids=parent_program_idx,
                is_best_program=is_best_program,
                outputs_by_val_id=(
                    dict(valset_evaluation.outputs_by_val_id) if valset_evaluation.outputs_by_val_id else None
                ),
                acceptance_score=acceptance_score,
                raw_aggregate=raw_aggregate,
            ),
        )

        log_detailed_metrics_after_discovering_new_program(
            logger=self.logger,
            gepa_state=state,
            new_program_idx=new_program_idx,
            valset_evaluation=valset_evaluation,
            objective_scores=state.prog_candidate_objective_scores[new_program_idx],
            experiment_tracker=self.experiment_tracker,
            linear_pareto_front_program_idx=linear_pareto_front_program_idx,
            valset_size=len(valset),
            val_evaluation_policy=self.val_evaluation_policy,
        )

        # Log candidate table row with instructions and metadata.
        # valset_score remains the evaluation-policy score (acceptance under the default policy).
        component_names = sorted(new_program.keys())
        columns = [
            "iteration",
            "candidate_idx",
            "parent_ids",
            "acceptance_score",
            "raw_aggregate",
            "valset_score",
            "is_best",
        ] + [f"text:{name}" for name in component_names]
        row = [
            iteration,
            new_program_idx,
            str(parent_program_idx),
            acceptance_score,
            raw_aggregate,
            valset_score,
            is_best_program,
        ] + [new_program[name] for name in component_names]
        self.experiment_tracker.log_table("candidates", columns=columns, data=[row])

        # Update candidate tree visualization
        self._log_candidate_tree(state)

        return new_program_idx, linear_pareto_front_program_idx

    # ------------------------------------------------------------------
    # Reflective proposal acceptance (shared by single, batch, and parallel paths)
    # ------------------------------------------------------------------

    def _uses_builtin_acceptance_criterion(self) -> bool:
        return isinstance(self.acceptance_criterion, StrictImprovementAcceptance | ImprovementOrEqualAcceptance)

    def _acceptance_log_metrics(
        self,
        proposal: CandidateProposal,
        state: GEPAState[RolloutOutput, DataId, CandidateT],
    ) -> tuple[float, float, float, float | None]:
        """Return ``(old_sum, new_sum, mean_delta, stagnation_bonus)`` for acceptance logging.

        ``mean_delta`` is ``mean(improvement())``. ``stagnation_bonus`` is
        returned when the criterion exposes ``_compute_stagnation_bonus`` and
        ``stagnation_bonus_enabled`` is true; otherwise ``None``.
        """
        old_sum = sum(proposal.subsample_scores_before or [])
        new_sum = sum(proposal.subsample_scores_after or [])
        mean_delta = mean_improvement(self.acceptance_criterion.improvement(proposal, state))
        stagnation_bonus: float | None = None
        if getattr(self.acceptance_criterion, "stagnation_bonus_enabled", False):
            compute_bonus = getattr(self.acceptance_criterion, "_compute_stagnation_bonus", None)
            if compute_bonus is not None:
                stagnation_bonus = float(compute_bonus(state))
        return old_sum, new_sum, mean_delta, stagnation_bonus

    def _report_rejected_proposal(
        self,
        proposal: CandidateProposal,
        iteration: int,
        state: GEPAState[RolloutOutput, DataId, CandidateT],
        dropped_by_selection: bool = False,
        reason_override: str | None = None,
    ) -> None:
        """Log and fire ``on_candidate_rejected`` for a non-selected proposal.

        ``dropped_by_selection=True`` means the proposal PASSED the acceptance
        criterion but was not picked by the selection strategy (e.g.
        BestImprovement/TopK) — the reason must say so rather than falsely
        claiming a score regression.
        """
        old_sum = sum(proposal.subsample_scores_before or [])
        new_sum = sum(proposal.subsample_scores_after or [])
        custom_reason = getattr(self.acceptance_criterion, "reject_reason", None)
        if reason_override is not None:
            reject_reason = reason_override
            reject_msg = f"Iteration {iteration}: {reject_reason}, skipping"
        elif dropped_by_selection:
            reject_reason = (
                f"Passed acceptance (score {old_sum} -> {new_sum}) but was not selected "
                f"by the selection strategy ({type(self.selection_strategy).__name__})"
            )
            reject_msg = f"Iteration {iteration}: {reject_reason}, skipping"
        elif custom_reason is not None:
            reject_reason = custom_reason(proposal, state)
            reject_msg = f"Iteration {iteration}: {reject_reason}"
        elif self._uses_builtin_acceptance_criterion():
            reject_msg = (
                f"Iteration {iteration}: New subsample score {new_sum} is not better than old score {old_sum}, skipping"
            )
            reject_reason = f"New subsample score {new_sum} not better than old score {old_sum}"
        else:
            _, _, mean_delta, stagnation_bonus = self._acceptance_log_metrics(proposal, state)
            bonus_suffix = f", stagnation bonus {stagnation_bonus:.4f}" if stagnation_bonus is not None else ""
            reject_msg = (
                f"Iteration {iteration}: Candidate rejected by acceptance criterion "
                f"(mean improvement {mean_delta:.4f}{bonus_suffix}), skipping"
            )
            reject_reason = (
                f"Candidate rejected by acceptance criterion "
                f"(mean improvement {mean_delta:.4f}{bonus_suffix}, threshold > 0)"
            )
        self.logger.log(reject_msg)
        self._log_proposal_lm_calls(iteration, proposal, candidate_idx=-1)
        notify_callbacks(
            self.callbacks,
            "on_candidate_rejected",
            CandidateRejectedEvent(
                iteration=iteration,
                old_score=old_sum,
                new_score=new_sum,
                reason=reject_reason,
            ),
        )

    def _log_accepted_proposal(
        self,
        proposal: CandidateProposal,
        iteration: int,
        state: GEPAState[RolloutOutput, DataId, CandidateT],
    ) -> float:
        """Log acceptance message and return ``new_sum``."""
        old_sum, new_sum, mean_delta, stagnation_bonus = self._acceptance_log_metrics(proposal, state)
        if self._uses_builtin_acceptance_criterion():
            accept_msg = (
                f"Iteration {iteration}: New subsample score {new_sum} is better than old score {old_sum}. "
                "Continue to full eval and add to candidate pool."
            )
        else:
            bonus_suffix = f", stagnation bonus {stagnation_bonus:.4f}" if stagnation_bonus is not None else ""
            accept_msg = (
                f"Iteration {iteration}: Candidate accepted "
                f"(mean improvement {mean_delta:.4f}{bonus_suffix}). "
                "Continue to full eval and add to candidate pool."
            )
        self.logger.log(accept_msg)
        return new_sum

    def _accept_reflective_proposal(
        self,
        proposal: CandidateProposal,
        iteration: int,
        state: GEPAState[RolloutOutput, DataId, CandidateT],
        *,
        iteration_id: str | None = None,
    ) -> bool:
        """Check acceptance, run full eval if accepted, fire callbacks.

        Returns True if the proposal was accepted.
        """
        if not self.acceptance_criterion.should_accept(proposal, state):
            self._report_rejected_proposal(proposal, iteration, state)
            return False

        new_sum = self._log_accepted_proposal(proposal, iteration, state)

        new_idx, _ = self._run_full_eval_and_add(
            new_program=cast(dict[str, CandidateT], proposal.candidate),
            state=state,
            parent_program_idx=proposal.parent_program_ids,
            iteration=iteration,
            iteration_id=iteration_id,
        )

        self._log_proposal_lm_calls(iteration, proposal, candidate_idx=new_idx)

        notify_callbacks(
            self.callbacks,
            "on_candidate_accepted",
            CandidateAcceptedEvent(
                iteration=iteration,
                new_candidate_idx=new_idx,
                new_score=new_sum,
                parent_ids=proposal.parent_program_ids,
            ),
        )
        return True

    def _process_proposal_output(
        self,
        output: ProposalOutput,
        iteration: int,
        trace_entry: dict,
        state: GEPAState[RolloutOutput, DataId, CandidateT],
    ) -> bool:
        """Apply deferred state updates from a ProposalOutput and run acceptance.

        Returns True if the proposal was accepted.
        """
        self.reflective_proposer.apply_proposal_output(output, state)
        trace_entry.update(output.trace_data)

        if output.proposal is None:
            self.logger.log(f"Iteration {iteration}: Reflective mutation did not propose a new candidate")
            return False

        accepted = self._accept_reflective_proposal(
            output.proposal,
            iteration,
            state,
            iteration_id=trace_entry.get("iteration_id"),
        )

        if accepted and self.merge_proposer is not None:
            self.merge_proposer.last_iter_found_new_program = True
            if self.merge_proposer.total_merges_tested < self.merge_proposer.max_merge_invocations:
                self.merge_proposer.merges_due += 1

        return accepted

    def _run_reflective_batch(
        self,
        proposals: list[CandidateProposal],
        state: GEPAState[RolloutOutput, DataId, CandidateT],
    ) -> bool:
        """Gate, select, full-eval, and add a batch of reflective proposals.

        The selection strategy is the authority over which proposals proceed:
        it receives ALL evaluated proposals together with the acceptance
        criterion. The built-in strategies apply the criterion; a custom
        strategy may deliberately surface a proposal the criterion would
        reject (e.g. exploration picks). Everything not selected fires
        ``on_candidate_rejected`` — including acceptance-passing proposals
        dropped by Best/TopK selection, which previously vanished without an
        event. Selected proposals are batch-evaluated on the valset (one
        :meth:`_evaluate_programs_on_valset` call) and added to the pool in
        order. Returns True if any proposal was accepted.
        """
        iteration = state.i + 1

        # The on-disk anchor was stamped on this trace entry when its iteration
        # slot was created; fall back to the legacy sequence anchor for trace
        # entries that predate it.
        trace_entry = state.full_program_trace[-1]
        iteration_id = trace_entry.get("iteration_id") or str(trace_entry.get("i", 0) + 1)

        # Capture evaluation side_info into the trace for agent consumption.
        # All of the batch's proposals share this iteration's trace entry; the
        # first proposal keeps the single-proposal schema agents already read.
        if self.write_agent_state and proposals:
            _record_proposal_evals(trace_entry, proposals[0])
            trace_entry["proposed_candidate"] = proposals[0].candidate

        # 1) Selection is authoritative; it sees every evaluated proposal and
        #    the acceptance criterion (no engine pre-filter). The criterion is
        #    memoized so each proposal is judged exactly once per batch even
        #    though both the strategy and the rejection classification below
        #    consult it — stateful/stochastic criteria stay coherent.
        criterion = _MemoizedAcceptance(self.acceptance_criterion)
        selected = self.selection_strategy.select(list(proposals), state, cast(AcceptanceCriterion, criterion))

        # Defensive: strategies must return proposals FROM the input list.
        input_ids = {id(p) for p in proposals}
        foreign = [p for p in selected if id(p) not in input_ids]
        if foreign:
            self.logger.log(
                f"Iteration {iteration}: selection strategy returned {len(foreign)} object(s) not from "
                "the proposal list; ignoring them (strategies must select from the given proposals)."
            )
            selected = [p for p in selected if id(p) in input_ids]

        # Deduplicate: identical child candidates selected in the same
        # iteration would each get a full valset eval and a pool entry.
        deduped: list[CandidateProposal] = []
        seen_candidates: set[str] = set()
        seen_ids: set[int] = set()
        duplicates: list[CandidateProposal] = []
        for p in selected:
            content_key = json.dumps(sorted(p.candidate.items()), default=json_default)
            if id(p) in seen_ids or content_key in seen_candidates:
                duplicates.append(p)
                continue
            seen_ids.add(id(p))
            seen_candidates.add(content_key)
            deduped.append(p)
        selected = deduped

        # 2) Report everything not selected as rejected, distinguishing
        #    acceptance failures from selection drops (memoized verdicts keep
        #    the reasons truthful at zero extra criterion calls).
        selected_ids = {id(p) for p in selected}
        for proposal in proposals:
            if id(proposal) in selected_ids:
                continue
            if any(proposal is d for d in duplicates):
                self._report_rejected_proposal(
                    proposal,
                    iteration,
                    state,
                    reason_override="Duplicate of another candidate selected this iteration",
                )
                continue
            passed_acceptance = criterion.should_accept(proposal, state)
            self._report_rejected_proposal(proposal, iteration, state, dropped_by_selection=passed_acceptance)

        if not selected:
            if self.write_agent_state:
                trace_entry["proposal_accepted"] = False
            return False

        # 3) Full-valset eval of the selected candidates (one batched, read-only call).
        for proposal in selected:
            notify_callbacks(
                self.callbacks,
                "on_full_evaluation_start",
                FullEvaluationStartEvent(
                    iteration=iteration,
                    parent_ids=proposal.parent_program_ids,
                    source="reflective",
                ),
            )
        valset_evals = self._evaluate_programs_on_valset(
            [cast(dict[str, CandidateT], p.candidate) for p in selected], state
        )

        # 4) Add each selected candidate to the pool, in order.
        any_accepted = False
        for k, (proposal, (valset_evaluation, num_actual_evals)) in enumerate(zip(selected, valset_evals, strict=True)):
            new_sum = self._log_accepted_proposal(proposal, iteration, state)
            # Each accepted candidate in a batch needs its own on-disk anchor.
            # The first keeps the iteration's id (back-compat: agents still find
            # the primary accepted candidate at ``iterations/<iteration_id>/``);
            # the rest get suffixed ids so their ``outputs/`` and
            # ``trajectories/`` no longer overwrite one another under the shared
            # id. ``_save_iteration_dirs`` reads these back from
            # ``iteration_ids_by_candidate_idx`` to emit one dir per candidate.
            candidate_iteration_id = iteration_id if k == 0 else f"{iteration_id}-{k}"
            new_idx, _ = self._add_evaluated_program(
                new_program=cast(dict[str, CandidateT], proposal.candidate),
                state=state,
                parent_program_idx=proposal.parent_program_ids,
                valset_evaluation=valset_evaluation,
                num_actual_evals=num_actual_evals,
                iteration=iteration,
                iteration_id=candidate_iteration_id,
            )
            self._log_proposal_lm_calls(iteration, proposal, candidate_idx=new_idx)
            notify_callbacks(
                self.callbacks,
                "on_candidate_accepted",
                CandidateAcceptedEvent(
                    iteration=iteration,
                    new_candidate_idx=new_idx,
                    new_score=new_sum,
                    parent_ids=proposal.parent_program_ids,
                ),
            )
            any_accepted = True
            if self.merge_proposer is not None:
                self.merge_proposer.last_iter_found_new_program = True
                if self.merge_proposer.total_merges_tested < self.merge_proposer.max_merge_invocations:
                    self.merge_proposer.merges_due += 1

        if self.write_agent_state:
            trace_entry["proposal_accepted"] = any_accepted

        return any_accepted

    # ------------------------------------------------------------------
    # Parallel reflective proposals (num_parallel_proposals > 1)
    # ------------------------------------------------------------------

    def _run_parallel_reflective_batch(
        self,
        state: GEPAState[RolloutOutput, DataId, CandidateT],
    ) -> bool:
        """Run multiple reflective proposals in parallel.

        Pre-samples N contexts sequentially, executes the heavy
        evaluate-propose-evaluate pipeline in parallel threads, then
        processes acceptances sequentially.
        """
        n = self.num_parallel_proposals

        # Step 1: Pre-sample N contexts (sequential)
        contexts = []
        trace_entries: list[dict] = []

        # First context uses the iteration slot already created by the caller
        trace_entry_0 = state.full_program_trace[-1]
        ctx_0 = self.reflective_proposer.prepare_proposal(state)
        trace_entry_0["selected_program_candidate"] = ctx_0.curr_candidate_idx
        trace_entry_0["subsample_ids"] = ctx_0.subsample_ids
        contexts.append(ctx_0)
        trace_entries.append(trace_entry_0)

        for _ in range(n - 1):
            if self._should_stop(state):
                break
            state.i += 1
            trace_entry: dict[str, Any] = {"i": state.i, "iteration_id": new_iteration_id()}
            state.full_program_trace.append(trace_entry)
            ctx = self.reflective_proposer.prepare_proposal(state)
            trace_entry["selected_program_candidate"] = ctx.curr_candidate_idx
            trace_entry["subsample_ids"] = ctx.subsample_ids
            contexts.append(ctx)
            trace_entries.append(trace_entry)

        if not contexts:
            return False

        # Step 2: Execute proposals in parallel (thread-safe heavy compute)
        outputs: list[ProposalOutput | None] = [None] * len(contexts)
        with ThreadPoolExecutor(max_workers=len(contexts)) as executor:
            future_to_idx = {
                executor.submit(self.reflective_proposer.execute_proposal, ctx, state): idx
                for idx, ctx in enumerate(contexts)
            }
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    outputs[idx] = future.result()
                except Exception as e:
                    self.logger.log(f"Iteration {contexts[idx].iteration}: Parallel proposal failed: {e}")
                    self.logger.log(traceback.format_exc())
                    notify_callbacks(
                        self.callbacks,
                        "on_error",
                        ErrorEvent(
                            iteration=contexts[idx].iteration,
                            exception=e,
                            will_continue=True,
                        ),
                    )

        # Step 3: Process acceptances sequentially
        any_accepted = False
        for _idx, (ctx, trace_entry, output) in enumerate(zip(contexts, trace_entries, outputs, strict=False)):
            if output is None:
                continue
            if self._process_proposal_output(output, ctx.iteration, trace_entry, state):
                any_accepted = True

        return any_accepted

    # ------------------------------------------------------------------
    # Main optimization loop
    # ------------------------------------------------------------------

    def run(self) -> GEPAState[RolloutOutput, DataId, CandidateT]:
        # Check tqdm availability if progress bar is enabled
        progress_bar = None
        if self.display_progress_bar:
            if tqdm is None:
                raise ImportError("tqdm must be installed when display_progress_bar is enabled")

            # Check if stop_callback contains MaxMetricCallsStopper
            total_calls: int | None = None
            stop_cb = self.stop_callback
            if stop_cb is not None:
                max_calls_attr = getattr(stop_cb, "max_metric_calls", None)
                if isinstance(max_calls_attr, int):
                    # Direct MaxMetricCallsStopper
                    total_calls = max_calls_attr
                else:
                    stoppers = getattr(stop_cb, "stoppers", None)
                    if stoppers is not None:
                        # CompositeStopper - iterate to find MaxMetricCallsStopper
                        for stopper in stoppers:
                            stopper_max = getattr(stopper, "max_metric_calls", None)
                            if isinstance(stopper_max, int):
                                total_calls = stopper_max
                                break

            if total_calls is not None:
                progress_bar = tqdm(total=total_calls, desc="GEPA Optimization", unit="rollouts")
            else:
                progress_bar = tqdm(desc="GEPA Optimization", unit="rollouts")
            progress_bar.update(0)

        # Prepare valset
        valset = self.valset
        if valset is None:
            raise ValueError("valset must be provided to GEPAEngine.run()")

        def valset_evaluator(
            program: dict[str, CandidateT],
            val_ids: list[Any],
        ) -> tuple[ValsetEvaluation[RolloutOutput, DataId], int]:
            # When write_agent_state is on, evaluate with traces so the seed's
            # trajectories land under iterations/seed/trajectories/.
            if self.write_agent_state:
                eval_result = self.adapter.evaluate(valset.fetch(val_ids), program, capture_traces=True)
                return (
                    ValsetEvaluation(
                        outputs_by_val_id=dict(zip(val_ids, eval_result.outputs, strict=False)),
                        scores_by_val_id=dict(zip(val_ids, eval_result.scores, strict=False)),
                        objective_scores_by_val_id=(
                            dict(zip(val_ids, eval_result.objective_scores, strict=False))
                            if eval_result.objective_scores is not None
                            else None
                        ),
                        trajectories_by_val_id=(
                            dict(zip(val_ids, eval_result.trajectories, strict=False))
                            if eval_result.trajectories is not None
                            else None
                        ),
                    ),
                    reported_metric_calls(eval_result.num_metric_calls, len(val_ids)),
                )

            (eval_result,) = invoke_batch_evaluate(
                self.adapter,
                [(program, valset.fetch(val_ids))],
                capture_traces=False,
            )
            outputs_dict = dict(zip(val_ids, eval_result.outputs, strict=False))
            scores_dict = dict(zip(val_ids, eval_result.scores, strict=False))
            objective_scores_dict = (
                dict(zip(val_ids, eval_result.objective_scores, strict=False))
                if eval_result.objective_scores is not None
                else None
            )
            return (
                ValsetEvaluation(
                    outputs_by_val_id=outputs_dict,
                    scores_by_val_id=scores_dict,
                    objective_scores_by_val_id=objective_scores_dict,
                ),
                reported_metric_calls(eval_result.num_metric_calls, len(val_ids)),
            )

        # Notify callbacks of optimization start (before seed valset eval)
        notify_callbacks(
            self.callbacks,
            "on_optimization_start",
            OptimizationStartEvent(
                seed_candidate=self.seed_candidate,
                trainset_size=len(self.reflective_proposer.trainset),
                valset_size=len(valset),
                config={
                    "perfect_score": self.perfect_score,
                    "seed": self.seed,
                    "track_best_outputs": self.track_best_outputs,
                },
            ),
        )

        # A saved state already holds the seed's valset scores, so a resumed run
        # skips the seed evaluation instead of spending metric calls on a result
        # that initialize_gepa_state would discard.
        resumed = self.run_dir is not None and os.path.exists(os.path.join(self.run_dir, "gepa_state.bin"))
        seed_valset_evaluation: ValsetEvaluation[RolloutOutput, DataId] | None = None
        seed_metric_calls: int | None = None
        if not resumed:
            # Evaluate seed candidate on valset (after on_optimization_start callback).
            # Policies may narrow the seed evaluation via the optional get_seed_eval_batch
            # hook; the state does not exist yet, so get_eval_batch cannot be used here.
            seed_batch_fn = getattr(self.val_evaluation_policy, "get_seed_eval_batch", None)
            seed_val_ids = list(seed_batch_fn(valset)) if seed_batch_fn is not None else list(valset.all_ids())
            seed_valset_evaluation, seed_metric_calls = valset_evaluator(self.seed_candidate, seed_val_ids)

        # Initialize state with pre-computed seed evaluation, or load the saved state on resume
        state = initialize_gepa_state(
            run_dir=self.run_dir,
            logger=self.logger,
            seed_valset_evaluation=seed_valset_evaluation,
            seed_candidate=self.seed_candidate,
            track_best_outputs=self.track_best_outputs,
            frontier_type=self.frontier_type,
            evaluation_cache=self._initial_evaluation_cache,
            seed_metric_calls=seed_metric_calls,
        )
        # Fresh runs: record the seed valset eval in the cache. On resume the seed scores already
        # live in state; writing the re-computed seed eval would desynchronize cache from
        # prog_candidate_per_example_scores.
        if seed_valset_evaluation is not None and state.evaluation_cache is not None:
            seed_ids = list(seed_valset_evaluation.scores_by_val_id)
            seed_obj = (
                [seed_valset_evaluation.objective_scores_by_val_id[eid] for eid in seed_ids]
                if seed_valset_evaluation.objective_scores_by_val_id is not None
                else None
            )
            state.evaluation_cache.put_batch(
                self.seed_candidate,
                seed_ids,
                [seed_valset_evaluation.outputs_by_val_id[eid] for eid in seed_ids],
                [seed_valset_evaluation.scores_by_val_id[eid] for eid in seed_ids],
                seed_obj,
                split=self.valset_cache_split,
            )

        # Seed uses the reserved iteration id — outputs/trajectories go under
        # iterations/seed/ alongside subsequent loop iterations. A resumed run
        # keeps the files written by the original run.
        if seed_valset_evaluation is not None:
            self._write_agent_iteration_files(SEED_ITERATION_ID, seed_valset_evaluation)

        # Restore adapter state from persisted state (only has effect on resume)
        self._sync_state_to_adapter(state)

        # Log run configuration
        self.experiment_tracker.log_config(
            {
                "seed": self.seed,
                "perfect_score": self.perfect_score,
                "frontier_type": self.frontier_type,
                "track_best_outputs": self.track_best_outputs,
                "use_cloudpickle": self.use_cloudpickle,
                "raise_on_exception": self.raise_on_exception,
                "trainset_size": len(self.reflective_proposer.trainset),
                "valset_size": len(valset),
                "seed_candidate_components": sorted(self.seed_candidate.keys()),
                "val_evaluation_policy": type(self.val_evaluation_policy).__name__,
                "has_merge_proposer": self.merge_proposer is not None,
                "run_dir": self.run_dir,
            }
        )

        # Log seed scores with the same metric names as later iterations
        # so they appear on the same charts in wandb/mlflow.
        seed_raw_scores = dict(state.prog_candidate_per_example_scores[0])
        seed_raw_aggregate, seed_coverage = state.get_program_average_val_subset(0)
        seed_acceptance = state.prog_candidate_acceptance_scores[0]
        seed_policy_score = self.val_evaluation_policy.get_valset_score(0, state)
        log_detailed_metrics_after_discovering_new_program(
            logger=self.logger,
            gepa_state=state,
            new_program_idx=0,
            valset_evaluation=ValsetEvaluation(
                outputs_by_val_id={},
                scores_by_val_id=seed_raw_scores,
            ),
            objective_scores=state.prog_candidate_objective_scores[0],
            experiment_tracker=self.experiment_tracker,
            linear_pareto_front_program_idx=0,
            valset_size=len(valset),
            val_evaluation_policy=self.val_evaluation_policy,
            program_label="seed",
        )

        # Notify callbacks of seed candidate's initial valset evaluation (iteration 0)
        # This provides the baseline performance before any optimization
        notify_callbacks(
            self.callbacks,
            "on_valset_evaluated",
            ValsetEvaluatedEvent(
                iteration=0,
                candidate_idx=0,
                candidate=state.program_candidates[0],
                scores_by_val_id=seed_raw_scores,
                average_score=seed_policy_score,
                num_examples_evaluated=seed_coverage,
                total_valset_size=len(valset),
                parent_ids=[],
                is_best_program=True,  # Seed is always best at iteration 0
                outputs_by_val_id=None,  # Outputs not tracked at initialization unless track_best_outputs=True
                acceptance_score=seed_acceptance,
                raw_aggregate=seed_raw_aggregate,
            ),
        )

        # Register budget hook to fire on_budget_updated callback in real-time
        def budget_hook(new_total: int, delta: int) -> None:
            notify_callbacks(
                self.callbacks,
                "on_budget_updated",
                BudgetUpdatedEvent(
                    iteration=state.i + 1,
                    metric_calls_used=new_total,
                    metric_calls_delta=delta,
                    metric_calls_remaining=self._get_remaining_budget(state),
                ),
            )

        state.add_budget_hook(budget_hook)

        # Merge scheduling
        if self.merge_proposer is not None:
            self.merge_proposer.last_iter_found_new_program = False

        # Resume with a different seed: add it like a minibatch-accepted child of
        # the saved seed (index 0). A seed already in the pool (saved seed or a
        # previously ingested one) keeps the #453 skip path.
        if resumed and self.seed_candidate not in state.program_candidates:
            state.i += 1
            state.full_program_trace.append({"i": state.i, "iteration_id": new_iteration_id()})
            new_idx, _ = self._run_full_eval_and_add(
                new_program=self.seed_candidate,
                state=state,
                parent_program_idx=[0],
            )
            state.full_program_trace[-1]["proposal_accepted"] = True
            notify_callbacks(
                self.callbacks,
                "on_candidate_accepted",
                CandidateAcceptedEvent(
                    iteration=state.i + 1,
                    new_candidate_idx=new_idx,
                    new_score=self.val_evaluation_policy.get_valset_score(new_idx, state),
                    parent_ids=[0],
                ),
            )

        # Main loop
        last_pbar_val = 0
        while not self._should_stop(state):
            if self.display_progress_bar and progress_bar is not None:
                delta = state.total_num_evals - last_pbar_val
                progress_bar.update(delta)
                last_pbar_val = state.total_num_evals

            assert state.is_consistent()
            proposal_accepted = False
            iteration_started = False
            evals_before_iteration = state.total_num_evals
            try:
                self._sync_adapter_state_to_state(state)
                state.save(
                    self.run_dir,
                    use_cloudpickle=self.use_cloudpickle,
                    write_agent_state=self.write_agent_state,
                )
                notify_callbacks(
                    self.callbacks,
                    "on_state_saved",
                    StateSavedEvent(
                        iteration=state.i + 1,
                        run_dir=self.run_dir,
                    ),
                )

                state.i += 1
                state.full_program_trace.append({"i": state.i, "iteration_id": new_iteration_id()})

                # Notify callbacks of iteration start
                notify_callbacks(
                    self.callbacks,
                    "on_iteration_start",
                    IterationStartEvent(
                        iteration=state.i + 1,
                        state=state,
                        trainset_loader=self.reflective_proposer.trainset,
                    ),
                )
                iteration_started = True

                # 1) Attempt merge first if scheduled and last iter found new program
                if self.merge_proposer is not None and self.merge_proposer.use_merge:
                    if self.merge_proposer.merges_due > 0 and self.merge_proposer.last_iter_found_new_program:
                        proposal = self.merge_proposer.propose(state)
                        self.merge_proposer.last_iter_found_new_program = False  # old behavior

                        if proposal is not None and proposal.tag == "merge":
                            parent_sums = [
                                sum(
                                    state.prog_candidate_per_example_scores[parent_id][val_id]
                                    for val_id in proposal.subsample_indices
                                )
                                for parent_id in proposal.parent_program_ids
                            ]
                            new_sum = sum(proposal.subsample_scores_after)

                            # Notify merge attempted
                            notify_callbacks(
                                self.callbacks,
                                "on_merge_attempted",
                                MergeAttemptedEvent(
                                    iteration=state.i + 1,
                                    parent_ids=proposal.parent_program_ids,
                                    merged_candidate=proposal.candidate,
                                ),
                            )

                            if new_sum >= max(parent_sums):
                                # ACCEPTED: consume one merge attempt and record it
                                new_idx, _ = self._run_full_eval_and_add(
                                    new_program=cast(dict[str, CandidateT], proposal.candidate),
                                    state=state,
                                    parent_program_idx=proposal.parent_program_ids,
                                    source="merge",
                                )
                                self.merge_proposer.merges_due -= 1
                                self.merge_proposer.total_merges_tested += 1
                                proposal_accepted = True

                                # Stamp the trace entry so the agent-state
                                # writer archives the merged candidate under
                                # this iteration's dir. Unlike the reflective
                                # path, the merge path never set this flag, so
                                # ``_save_iteration_dirs`` saw ``accepted=None``
                                # and skipped the merged candidate's components
                                # and val_scores.
                                if self.write_agent_state:
                                    state.full_program_trace[-1]["proposal_accepted"] = True

                                # Notify merge accepted
                                notify_callbacks(
                                    self.callbacks,
                                    "on_merge_accepted",
                                    MergeAcceptedEvent(
                                        iteration=state.i + 1,
                                        new_candidate_idx=new_idx,
                                        parent_ids=proposal.parent_program_ids,
                                    ),
                                )
                                notify_callbacks(
                                    self.callbacks,
                                    "on_candidate_accepted",
                                    CandidateAcceptedEvent(
                                        iteration=state.i + 1,
                                        new_candidate_idx=new_idx,
                                        new_score=new_sum,
                                        parent_ids=proposal.parent_program_ids,
                                    ),
                                )
                                continue  # skip reflective this iteration
                            else:
                                # REJECTED: do NOT consume merges_due or total_merges_tested
                                self.logger.log(
                                    f"Iteration {state.i + 1}: New program subsample score {new_sum} "
                                    f"is worse than both parents {parent_sums}, skipping merge"
                                )
                                # Notify merge rejected
                                notify_callbacks(
                                    self.callbacks,
                                    "on_merge_rejected",
                                    MergeRejectedEvent(
                                        iteration=state.i + 1,
                                        parent_ids=proposal.parent_program_ids,
                                        reason=f"Merged score {new_sum} worse than both parents {parent_sums}",
                                    ),
                                )
                                # Skip reflective this iteration (old behavior)
                                continue

                    # Old behavior: regardless of whether we attempted, clear the flag before reflective
                    self.merge_proposer.last_iter_found_new_program = False

                # 2) Reflective mutation proposer
                if self.num_parallel_proposals > 1:
                    proposal_accepted = self._run_parallel_reflective_batch(state)
                else:
                    proposals = self.reflective_proposer.propose(state)
                    if not proposals:
                        self.logger.log(f"Iteration {state.i + 1}: Reflective mutation did not propose a new candidate")
                        continue

                    proposal_accepted = self._run_reflective_batch(proposals, state)

            except Exception as e:
                self.logger.log(f"Iteration {state.i + 1}: Exception during optimization: {e}")
                self.logger.log(traceback.format_exc())
                made_progress = state.total_num_evals > evals_before_iteration
                # Notify error callback
                notify_callbacks(
                    self.callbacks,
                    "on_error",
                    ErrorEvent(
                        iteration=state.i + 1,
                        exception=e,
                        will_continue=not self.raise_on_exception and made_progress,
                    ),
                )
                if self.raise_on_exception or not made_progress:
                    raise e
                else:
                    continue
            finally:
                # Notify iteration end only if the iteration actually started
                # (i.e., on_iteration_start was called successfully)
                if iteration_started:
                    notify_callbacks(
                        self.callbacks,
                        "on_iteration_end",
                        IterationEndEvent(
                            iteration=state.i + 1,
                            state=state,
                            proposal_accepted=proposal_accepted,
                        ),
                    )

        # Close progress bar if it exists
        if self.display_progress_bar and progress_bar is not None:
            progress_bar.close()

        self._sync_adapter_state_to_state(state)
        state.save(
            self.run_dir,
            use_cloudpickle=self.use_cloudpickle,
            write_agent_state=self.write_agent_state,
        )

        # Notify optimization end
        best_candidate_idx = self.val_evaluation_policy.get_best_program(state)
        notify_callbacks(
            self.callbacks,
            "on_optimization_end",
            OptimizationEndEvent(
                best_candidate_idx=best_candidate_idx,
                total_iterations=state.i,
                total_metric_calls=state.total_num_evals,
                final_state=state,
            ),
        )

        # Log final summary: seed candidate, best candidate, and all candidates table
        best_candidate = state.program_candidates[best_candidate_idx]
        best_score = self.val_evaluation_policy.get_valset_score(best_candidate_idx, state)
        best_acceptance = state.prog_candidate_acceptance_scores[best_candidate_idx]
        best_raw_aggregate, _ = state.get_program_average_val_subset(best_candidate_idx)
        summary: dict[str, Any] = {
            "best_candidate_idx": best_candidate_idx,
            "best_acceptance_score": best_acceptance,
            "best_raw_aggregate": best_raw_aggregate,
            "best_valset_score": best_score,
            "total_iterations": state.i,
            "total_candidates": len(state.program_candidates),
        }
        for name in sorted(self.seed_candidate.keys()):
            summary[f"seed/{name}"] = self.seed_candidate[name]
            summary[f"best/{name}"] = best_candidate[name]
        self.experiment_tracker.log_summary(summary)

        return state

    def _log_proposal_lm_calls(
        self,
        iteration: int,
        proposal: Any,
        candidate_idx: int,
    ) -> None:
        """Log per-component LM prompt / raw-output from a proposal to the experiment tracker.

        Appends one row per component to the ``"proposals"`` table.
        ``candidate_idx`` is the assigned index for accepted proposals,
        or ``-1`` for rejected ones — making it easy to join with the
        ``"candidates"`` table in WandB / MLflow.
        """
        metadata = proposal.metadata or {}
        status = "accepted" if candidate_idx >= 0 else "rejected"
        subsample_before = sum(proposal.subsample_scores_before)
        subsample_after = sum(proposal.subsample_scores_after)
        parent_ids_str = str(proposal.parent_program_ids)
        components = {k.split(":", 1)[1] for k in metadata if k.startswith("prompt:") or k.startswith("raw_lm_output:")}

        # Strategy diagnostics are stored separately from the final LM prompt
        # and output columns. This keeps ComBEE's map/reduce details queryable
        # without duplicating them once per component in the proposals table.
        reflection_metadata = {
            key: value
            for key, value in metadata.items()
            if key != "proposal_id" and not key.startswith(("prompt:", "raw_lm_output:"))
        }
        if reflection_metadata:
            self.experiment_tracker.log_table(
                "proposal_reflection_metadata",
                columns=["iteration", "status", "candidate_idx", "parent_ids", "proposal_id", "reflection_metadata"],
                data=[
                    [
                        iteration,
                        status,
                        candidate_idx,
                        parent_ids_str,
                        metadata.get("proposal_id", ""),
                        json.dumps(reflection_metadata, sort_keys=True, default=str),
                    ]
                ],
            )

        if not components:
            return

        rows = []
        for comp in sorted(components):
            prompt = metadata.get(f"prompt:{comp}", "")
            raw_output = metadata.get(f"raw_lm_output:{comp}", "")
            proposed_text = proposal.candidate.get(comp, "")
            rows.append(
                [
                    iteration,
                    comp,
                    status,
                    candidate_idx,
                    parent_ids_str,
                    subsample_before,
                    subsample_after,
                    prompt if isinstance(prompt, str) else str(prompt),
                    raw_output,
                    proposed_text,
                ]
            )

        self.experiment_tracker.log_table(
            "proposals",
            columns=[
                "iteration",
                "component",
                "status",
                "candidate_idx",
                "parent_ids",
                "subsample_score_before",
                "subsample_score_after",
                "prompt",
                "raw_lm_output",
                "proposed_text",
            ],
            data=rows,
        )

    def _log_candidate_tree(self, state: GEPAState[RolloutOutput, DataId, CandidateT]) -> None:
        """Generate and log the candidate tree visualization."""
        try:
            from gepa.visualization import candidate_tree_html

            html_content = candidate_tree_html(state)
            self.experiment_tracker.log_html(html_content, key="candidate_tree")
            if self.run_dir is not None:
                tree_path = os.path.join(self.run_dir, "candidate_tree.html")
                with open(tree_path, "w") as f:
                    f.write(html_content)
        except Exception as e:
            self.logger.log(f"Warning: Failed to generate candidate tree visualization: {e}")

    def _should_stop(self, state: GEPAState[RolloutOutput, DataId, CandidateT]) -> bool:
        """Check if the optimization should stop."""
        if self._stop_requested:
            return True
        if self.stop_callback and self.stop_callback(state):
            return True
        return False

    def _get_remaining_budget(self, state: GEPAState[RolloutOutput, DataId, CandidateT]) -> int | None:
        """Get remaining metric calls budget, or None if unlimited."""
        stop_cb = self.stop_callback
        if stop_cb is None:
            return None

        max_calls = getattr(stop_cb, "max_metric_calls", None)
        if isinstance(max_calls, int):
            return max(0, max_calls - state.total_num_evals)

        # Check for CompositeStopper
        stoppers = getattr(stop_cb, "stoppers", None)
        if stoppers is not None:
            for stopper in stoppers:
                stopper_max = getattr(stopper, "max_metric_calls", None)
                if isinstance(stopper_max, int):
                    return max(0, stopper_max - state.total_num_evals)

        return None

    def request_stop(self) -> None:
        """Manually request the optimization to stop gracefully."""
        self.logger.log("Stop requested manually. Initiating graceful shutdown...")
        self._stop_requested = True
