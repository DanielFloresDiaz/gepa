# Copyright (c) 2025 Lakshya A Agrawal and the GEPA contributors
# https://github.com/gepa-ai/gepa

import inspect
import threading
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from gepa.core.adapter import (
    CandidateT,
    DataInst,
    EvaluationBatch,
    GEPAAdapter,
    ProposalFn,
    ReflectiveDatasetEnricher,
    RolloutOutput,
    Trajectory,
    invoke_batch_evaluate,
)
from gepa.core.callbacks import (
    CandidateSelectedEvent,
    EvaluationEndEvent,
    EvaluationSkippedEvent,
    EvaluationStartEvent,
    GEPACallback,
    MinibatchSampledEvent,
    ProposalStartEvent,
    ReflectiveDatasetBuiltEvent,
    make_proposal_end_event,
    notify_callbacks,
)
from gepa.core.data_loader import DataId, DataLoader, ensure_loader
from gepa.core.state import TRAINSET_CACHE_SPLIT, GEPAState, _candidate_hash
from gepa.proposer.base import CandidateProposal, SubsampleEvaluation
from gepa.proposer.reflective_mutation.base import (
    CandidateSelector,
    LanguageModel,
    ReflectionComponentSelector,
)
from gepa.proposer.reflective_mutation.reflection_lm import ReflectionLM, StatelessReflectionLM
from gepa.strategies.batch_sampler import BatchSampler
from gepa.strategies.instruction_proposal import InstructionProposalSignature
from gepa.strategies.proposal_sampling import ProposalTask, SamplingStrategy, SingleMutationSampling


def _get_adapter_proposer_with_name(adapter: Any) -> tuple[ProposalFn[Any] | None, str | None]:
    """Return ``(proposer_fn, attr_name)`` for an adapter's custom proposal method."""
    adapter_dict = getattr(adapter, "__dict__", {})
    has_explicit_improvements = "propose_improvements" in adapter_dict or hasattr(type(adapter), "propose_improvements")
    if has_explicit_improvements:
        propose_improvements = getattr(adapter, "propose_improvements", None)
        if propose_improvements is not None:
            return propose_improvements, "adapter.propose_improvements"
    has_explicit_new_texts = "propose_new_texts" in adapter_dict or hasattr(type(adapter), "propose_new_texts")
    if has_explicit_new_texts:
        propose_new_texts = getattr(adapter, "propose_new_texts", None)
        if propose_new_texts is not None:
            return propose_new_texts, "adapter.propose_new_texts"
    return None, None


def _get_adapter_proposer(adapter: Any) -> ProposalFn[Any] | None:
    """Return the adapter's custom proposal method, supporting both ``propose_improvements`` and ``propose_new_texts``."""
    return _get_adapter_proposer_with_name(adapter)[0]


@dataclass
class ProposalContext:
    """Pre-sampled context for a single proposal worker.

    Created by :meth:`ReflectiveMutationProposer.prepare_proposal` (sequential),
    then consumed by :meth:`ReflectiveMutationProposer.execute_proposal` (parallel-safe).
    """

    iteration: int
    curr_candidate_idx: int
    curr_candidate: dict[str, Any]
    curr_candidate_score: float
    subsample_ids: list
    minibatch: list
    parent_ids: list[int]
    is_seed_candidate: bool
    iteration_id: str | None = None


@dataclass
class ProposalOutput:
    """Result from :meth:`ReflectiveMutationProposer.execute_proposal`.

    Contains the proposal plus deferred state updates that must be applied
    sequentially via :meth:`ReflectiveMutationProposer.apply_proposal_output`.
    """

    proposal: CandidateProposal | None
    total_evals: int
    trace_data: dict[str, Any] = field(default_factory=dict)
    cache_entry: tuple | None = None


class ReflectiveMutationProposer:
    """Implements the reflective mutation flow.

    Each iteration, the proposer:

    1. Samples one or more (parent, minibatch) tasks via ``sampling_strategy``
    2. Batch-evaluates all parents (deduplicated)
    3. For each task: builds a reflective dataset and proposes improvements
    4. Batch-evaluates all children
    5. Returns ALL evaluated proposals as :class:`CandidateProposal` objects —
       acceptance and selection are applied by the engine, which is the single
       accept+select authority

    With the default ``SingleMutationSampling``, this produces exactly one
    task per iteration — matching GEPA's original sequential behavior.

    Also exposes :meth:`prepare_proposal` / :meth:`execute_proposal` /
    :meth:`apply_proposal_output` for thread-pool parallel proposals
    (``num_parallel_proposals > 1``).
    """

    def __init__(
        self,
        logger: Any,
        trainset: list[DataInst] | DataLoader[DataId, DataInst],
        adapter: GEPAAdapter[DataInst, Trajectory, RolloutOutput, Any],
        candidate_selector: CandidateSelector,
        module_selector: ReflectionComponentSelector,
        batch_sampler: BatchSampler[DataId, DataInst],
        perfect_score: float | None,
        skip_perfect_score: bool,
        experiment_tracker: Any,
        reflection_lm: LanguageModel | None = None,
        reflection_prompt_template: str | dict[str, str] | None = None,
        custom_candidate_proposer: ProposalFn[Any] | None = None,
        callbacks: list[GEPACallback] | None = None,
        sampling_strategy: SamplingStrategy | None = None,
        reflection_strategy: ReflectionLM | None = None,
        reflective_dataset_enricher: ReflectiveDatasetEnricher[Trajectory, RolloutOutput, Any] | None = None,
    ):
        self.logger = logger
        self.trainset = ensure_loader(trainset)
        self.adapter = adapter
        self.candidate_selector = candidate_selector
        self.module_selector = module_selector
        self.batch_sampler = batch_sampler
        self.perfect_score = perfect_score
        self.skip_perfect_score = skip_perfect_score
        self.experiment_tracker = experiment_tracker
        self.reflection_lm = reflection_lm
        self.custom_candidate_proposer = custom_candidate_proposer
        self.callbacks = callbacks
        self.sampling_strategy: SamplingStrategy = sampling_strategy or SingleMutationSampling()
        self.reflective_dataset_enricher = reflective_dataset_enricher
        self._lock = threading.Lock()

        self.reflection_prompt_template = reflection_prompt_template

        if isinstance(reflection_prompt_template, dict):
            for _param_name, template in reflection_prompt_template.items():
                InstructionProposalSignature.validate_prompt_template(template)
        else:
            InstructionProposalSignature.validate_prompt_template(reflection_prompt_template)

        adapter_proposer, adapter_owner = _get_adapter_proposer_with_name(adapter)
        if reflection_strategy is not None and (adapter_proposer is not None or custom_candidate_proposer is not None):
            owner = adapter_owner if adapter_owner is not None else "custom_candidate_proposer"
            raise ValueError(
                f"reflection_strategy was provided, but {owner} owns proposal generation "
                "and the reflection strategy would be silently ignored. Remove one of the two."
            )

        # Reflection LM (#329 Phase 1); None when an adapter/custom proposer owns
        # reflection. An injected reflection_strategy — any ReflectionLM
        # implementation, e.g. session-based or ComBEE-style aggregating
        # reflectors (#329 Phase 2/3) — takes precedence over the stateless
        # default built from the raw reflection_lm callable.
        if reflection_strategy is not None:
            _bind_template = getattr(reflection_strategy, "bind_reflection_prompt_template", None)
            if callable(_bind_template):
                _bind_template(reflection_prompt_template)
        self._reflection_lm: ReflectionLM | None = reflection_strategy or (
            StatelessReflectionLM(reflection_lm, reflection_prompt_template, logger)
            if reflection_lm is not None
            else None
        )

        if self.skip_perfect_score and self.perfect_score is None:
            raise ValueError(
                "perfect_score must be provided when skip_perfect_score is True. "
                "If you do not have a perfect target score, set skip_perfect_score=False."
            )

    def propose_improvements(
        self,
        candidate: dict[str, CandidateT],
        reflective_dataset: Mapping[str, Sequence[Mapping[str, Any]]],
        components_to_update: list[str],
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, CandidateT], dict[str, str | list[dict[str, Any]]], dict[str, str], dict[str, Any]]:
        """Propose new component values for the given components.

        ``metadata`` is an open-ended context dict forwarded to
        ``custom_candidate_proposer`` when its signature accepts a ``metadata``
        keyword (or ``**kwargs``); 3-positional-arg proposers are called
        without it. Keys GEPA currently supplies are both
        on-disk anchors: ``"iteration_id"`` — this proposal's own slot
        (``iterations/<iteration_id>/``); and ``"parent_iteration_id"`` — the
        parent candidate's slot. The adapter-owned ``propose_improvements`` path
        keeps its 3-positional signature.

        Returns:
            A tuple of (proposed_improvements, prompts, raw_lm_outputs, reflection_metadata)
            where the first three are dicts keyed by component name and
            ``reflection_metadata`` is the ReflectionLM's free-form diagnostics
            (empty for single-call reflectors; multi-call strategies such as
            ComBEE record per-call intermediates here).
        """
        empty: dict[str, str | list[dict[str, Any]]] = {}
        adapter_proposer = _get_adapter_proposer(self.adapter)
        if adapter_proposer is not None:
            return cast(
                tuple[dict[str, CandidateT], dict[str, str | list[dict[str, Any]]], dict[str, str], dict[str, Any]],
                (
                    adapter_proposer(cast(dict[str, Any], candidate), reflective_dataset, components_to_update),
                    empty,
                    {},
                    {},
                ),
            )

        if self.custom_candidate_proposer is not None:
            # Custom proposers may use the 3-positional signature; only
            # pass metadata= when the signature accepts it.
            try:
                sig = inspect.signature(self.custom_candidate_proposer)
                accepts_metadata = "metadata" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
            except (TypeError, ValueError):
                accepts_metadata = False
            proposed = self.custom_candidate_proposer(
                cast(dict[str, Any], candidate),
                reflective_dataset,
                components_to_update,
                **({"metadata": metadata} if accepts_metadata else {}),
            )
            return cast(
                tuple[dict[str, CandidateT], dict[str, str | list[dict[str, Any]]], dict[str, str], dict[str, Any]],
                (proposed, empty, {}, {}),
            )

        if self._reflection_lm is None:
            raise ValueError("reflection_lm must be provided when adapter.propose_improvements is None.")

        # Delegate to the ReflectionLM (#329 Phase 1). Stateful implementations
        # return a successor carrying accumulated context; chain it so session
        # state actually persists (stateless implementations return self,
        # making this a no-op).
        proposal, next_lm = self._reflection_lm.reflect(
            cast(dict[str, str], candidate), reflective_dataset, components_to_update
        )
        self._reflection_lm = next_lm
        return cast(
            tuple[dict[str, CandidateT], dict[str, str | list[dict[str, Any]]], dict[str, str], dict[str, Any]],
            (proposal.new_texts, proposal.prompts, proposal.raw_lm_outputs, proposal.metadata),
        )

    # Alias for upstream callers/tests that invoke propose_new_texts directly.
    propose_new_texts = propose_improvements

    def _propose_texts_batch(
        self,
        jobs: list[tuple[dict[str, Any], Mapping[str, Sequence[Mapping[str, Any]]], list[str]]],
        metadatas: list[Mapping[str, Any] | None] | None = None,
    ) -> list[tuple[dict[str, Any], dict[str, str | list[dict[str, Any]]], dict[str, str], dict[str, Any]]]:
        """Propose new component values for many tasks, batching the reflection LM calls.

        ReflectionLM implementations that provide ``reflect_many`` (e.g. the
        stateless default, which issues one ``litellm.batch_completion``
        covering every task/component) are batched; implementations that only
        provide ``reflect()`` are called once per task. When an adapter
        proposer or custom proposer owns the call, fall back to one invocation
        per task — their batching, if any, is their concern. ``metadatas`` is
        index-aligned with ``jobs`` and forwarded per task on that fallback
        path (custom proposers receive it via ``metadata=``).
        """
        mds: list[Mapping[str, Any] | None] = metadatas if metadatas is not None else [None] * len(jobs)
        if (
            _get_adapter_proposer(self.adapter) is not None
            or self.custom_candidate_proposer is not None
            or self._reflection_lm is None
        ):
            return [
                self.propose_improvements(cand, refds, comps, metadata=md)
                for (cand, refds, comps), md in zip(jobs, mds, strict=True)
            ]

        # SingleMutationSampling is #307's original execution path. Going
        # through reflect_many([job]) lets a batch-capable LM change its call
        # transport (and potentially its result) despite there being no PxN
        # parallelism to exploit.
        if len(jobs) == 1:
            return [self.propose_improvements(*jobs[0], metadata=mds[0])]

        reflect_many = getattr(self._reflection_lm, "reflect_many", None)
        if reflect_many is not None:
            results = list(reflect_many(jobs))
            if len(results) != len(jobs):
                raise ValueError(f"ReflectionLM.reflect_many returned {len(results)} results for {len(jobs)} jobs")
        else:
            results = []
            for cand, refds, comps in jobs:
                proposal, next_lm = self._reflection_lm.reflect(cand, refds, comps)
                self._reflection_lm = next_lm  # chain stateful reflectors
                results.append((proposal, next_lm))
        if results:
            # For batched reflection, chain to the final returned successor.
            self._reflection_lm = results[-1][1]
        return [
            (proposal.new_texts, proposal.prompts, proposal.raw_lm_outputs, proposal.metadata)
            for proposal, _next_lm in results
        ]

    def _propose_texts_batch_safe(
        self,
        jobs: list[tuple[dict[str, Any], Mapping[str, Sequence[Mapping[str, Any]]], list[str]]],
        metadatas: list[Mapping[str, Any] | None] | None = None,
    ) -> list[tuple[dict[str, Any], dict[str, str | list[dict[str, Any]]], dict[str, str], dict[str, Any]] | None]:
        """Like :meth:`_propose_texts_batch`, but isolates per-task failures.

        Returns ``None`` in the slot of any task whose reflection raised, so one
        bad task (or a failed batch) does not sink the whole iteration.
        """
        if not jobs:
            return []
        mds: list[Mapping[str, Any] | None] = metadatas if metadatas is not None else [None] * len(jobs)
        try:
            return list(self._propose_texts_batch(jobs, mds))
        except Exception as e:
            self.logger.log(f"Batched reflection failed ({e}); retrying per task.")
            self.logger.log(traceback.format_exc())
            out: list[
                tuple[dict[str, Any], dict[str, str | list[dict[str, Any]]], dict[str, str], dict[str, Any]] | None
            ] = []
            for (cand, refds, comps), md in zip(jobs, mds, strict=True):
                try:
                    out.append(self.propose_improvements(cand, refds, comps, metadata=md))
                except Exception as e2:
                    self.logger.log(f"Per-task reflection failed: {e2}")
                    out.append(None)
            return out

    # ------------------------------------------------------------------
    # Batch evaluate helper
    # ------------------------------------------------------------------

    def _batch_evaluate(self, items: list[tuple[dict[str, Any], list]]) -> list[EvaluationBatch]:
        """Evaluate (candidate, batch) pairs via the adapter's batch_evaluate or fallback."""
        return invoke_batch_evaluate(self.adapter, items, capture_traces=True)

    # ------------------------------------------------------------------
    # Thread-pool parallel proposal helpers (num_parallel_proposals > 1)
    # ------------------------------------------------------------------

    def prepare_proposal(self, state: GEPAState[Any, Any, Any]) -> ProposalContext:
        """Select parent candidate and sample minibatch. Must be called sequentially.

        Mutates RNG state via ``candidate_selector`` and ``batch_sampler``,
        logs selection metrics, and fires pre-execution callbacks.
        """
        i = state.i + 1

        curr_candidate_idx = self.candidate_selector.select_candidate_idx(state)
        curr_candidate = state.program_candidates[curr_candidate_idx]
        curr_candidate_score = state.program_full_acceptance_scores_val_set[curr_candidate_idx]
        self.logger.log(
            f"Iteration {i}: Selected candidate {curr_candidate_idx} acceptance score: {curr_candidate_score}"
        )

        notify_callbacks(
            self.callbacks,
            "on_candidate_selected",
            CandidateSelectedEvent(
                iteration=i,
                candidate_idx=curr_candidate_idx,
                candidate=curr_candidate,
                score=curr_candidate_score,
            ),
        )

        self.experiment_tracker.log_metrics(
            {
                "iteration": i,
                "selected_program_candidate": curr_candidate_idx,
                "total_metric_calls": state.total_num_evals,
            },
            step=i,
        )

        subsample_ids = self.batch_sampler.next_minibatch_ids(self.trainset, state)
        notify_callbacks(
            self.callbacks,
            "on_minibatch_sampled",
            MinibatchSampledEvent(
                iteration=i,
                minibatch_ids=subsample_ids,
                trainset_size=len(self.trainset),
            ),
        )
        minibatch = self.trainset.fetch(subsample_ids)

        curr_parent_ids = [p for p in state.parent_program_for_candidate[curr_candidate_idx] if p is not None]
        is_seed_candidate = curr_candidate_idx == 0

        trace_entry = state.full_program_trace[-1] if state.full_program_trace else {}
        iteration_id = trace_entry.get("iteration_id") or str(trace_entry.get("i", state.i) + 1)

        return ProposalContext(
            iteration=i,
            curr_candidate_idx=curr_candidate_idx,
            curr_candidate=curr_candidate,
            curr_candidate_score=curr_candidate_score,
            subsample_ids=subsample_ids,
            minibatch=minibatch,
            parent_ids=curr_parent_ids,
            is_seed_candidate=is_seed_candidate,
            iteration_id=iteration_id,
        )

    def execute_proposal(self, ctx: ProposalContext, state: GEPAState[Any, Any, Any]) -> ProposalOutput:
        """Run the evaluation + proposal pipeline. Safe for parallel execution.

        The only state mutation is the module_selector (e.g. RoundRobin counter),
        which is protected by a lock. All other state updates are deferred to
        :meth:`apply_proposal_output`.
        """
        i = ctx.iteration
        iteration_id = ctx.iteration_id or str(i)
        trace_data: dict[str, Any] = {
            # Legacy trace key: index of the candidate selected for mutation.
            "selected_program_candidate": ctx.curr_candidate_idx,
            "subsample_ids": ctx.subsample_ids,
        }
        total_evals = 0
        cache_entry = None

        # 1) Evaluate current candidate with traces
        notify_callbacks(
            self.callbacks,
            "on_evaluation_start",
            EvaluationStartEvent(
                iteration=i,
                candidate_idx=ctx.curr_candidate_idx,
                batch_size=len(ctx.minibatch),
                capture_traces=True,
                parent_ids=ctx.parent_ids,
                inputs=ctx.minibatch,
                is_seed_candidate=ctx.is_seed_candidate,
            ),
        )
        eval_curr = self.adapter.evaluate(ctx.minibatch, ctx.curr_candidate, capture_traces=True)
        total_evals += eval_curr.num_metric_calls if eval_curr.num_metric_calls is not None else len(ctx.subsample_ids)
        trace_data["subsample_scores"] = eval_curr.scores
        notify_callbacks(
            self.callbacks,
            "on_evaluation_end",
            EvaluationEndEvent(
                iteration=i,
                candidate_idx=ctx.curr_candidate_idx,
                scores=eval_curr.scores,
                has_trajectories=bool(eval_curr.trajectories),
                parent_ids=ctx.parent_ids,
                outputs=eval_curr.outputs,
                trajectories=eval_curr.trajectories,
                objective_scores=eval_curr.objective_scores,
                is_seed_candidate=ctx.is_seed_candidate,
            ),
        )

        # Prepare cache entry for parent evaluation
        objective_scores_list = list(eval_curr.objective_scores) if eval_curr.objective_scores else None
        cache_entry = (
            ctx.curr_candidate,
            ctx.subsample_ids,
            eval_curr.outputs,
            eval_curr.scores,
            objective_scores_list,
        )

        if not eval_curr.trajectories or len(eval_curr.trajectories) == 0:
            self.logger.log(f"Iteration {i}: No trajectories captured. Skipping.")
            notify_callbacks(
                self.callbacks,
                "on_evaluation_skipped",
                EvaluationSkippedEvent(
                    iteration=i,
                    candidate_idx=ctx.curr_candidate_idx,
                    reason="no_trajectories",
                    scores=eval_curr.scores,
                    is_seed_candidate=ctx.is_seed_candidate,
                ),
            )
            return ProposalOutput(
                proposal=None, total_evals=total_evals, trace_data=trace_data, cache_entry=cache_entry
            )

        if (
            self.skip_perfect_score
            and self.perfect_score is not None
            and all(s is not None and s >= self.perfect_score for s in eval_curr.scores)
        ):
            self.logger.log(f"Iteration {i}: All subsample scores perfect. Skipping.")
            notify_callbacks(
                self.callbacks,
                "on_evaluation_skipped",
                EvaluationSkippedEvent(
                    iteration=i,
                    candidate_idx=ctx.curr_candidate_idx,
                    reason="all_scores_perfect",
                    scores=eval_curr.scores,
                    is_seed_candidate=ctx.is_seed_candidate,
                ),
            )
            return ProposalOutput(
                proposal=None, total_evals=total_evals, trace_data=trace_data, cache_entry=cache_entry
            )

        # 2) Decide which components to update (lock protects RoundRobin state mutation)
        with self._lock:
            components_to_update = self.module_selector(
                state, eval_curr.trajectories, eval_curr.scores, ctx.curr_candidate_idx, ctx.curr_candidate
            )

        # 3) Build reflective dataset and propose component improvements
        try:
            reflective_dataset = self.adapter.make_reflective_dataset(
                ctx.curr_candidate, eval_curr, components_to_update
            )
            if self.reflective_dataset_enricher is not None:
                reflective_dataset = self.reflective_dataset_enricher(
                    candidate=ctx.curr_candidate,
                    eval_batch=eval_curr,
                    components_to_update=components_to_update,
                    reflective_dataset=reflective_dataset,
                )

            reflective_dataset_concrete: dict[str, list[dict[str, Any]]] = {
                k: [dict(item) for item in v] for k, v in reflective_dataset.items()
            }

            notify_callbacks(
                self.callbacks,
                "on_reflective_dataset_built",
                ReflectiveDatasetBuiltEvent(
                    iteration=i,
                    iteration_id=iteration_id,
                    candidate_idx=ctx.curr_candidate_idx,
                    components=components_to_update,
                    dataset=reflective_dataset_concrete,
                ),
            )

            notify_callbacks(
                self.callbacks,
                "on_proposal_start",
                ProposalStartEvent(
                    iteration=i,
                    parent_candidate=ctx.curr_candidate,
                    components=components_to_update,
                    reflective_dataset=reflective_dataset_concrete,
                ),
            )

            parent_iter_id = (
                state.iteration_id_for_candidate_idx(ctx.curr_candidate_idx)
                if hasattr(state, "iteration_id_for_candidate_idx")
                else None
            )
            proposed_improvements, prompts, raw_lm_outputs, reflection_metadata = self.propose_improvements(
                ctx.curr_candidate,
                reflective_dataset,
                components_to_update,
                metadata={"iteration_id": iteration_id, "parent_iteration_id": parent_iter_id},
            )

            _lm_metadata: dict[str, Any] = {}
            for comp in proposed_improvements:
                _lm_metadata[f"prompt:{comp}"] = prompts.get(comp, "")
                _lm_metadata[f"raw_lm_output:{comp}"] = raw_lm_outputs.get(comp, "")
            for meta_key, meta_val in (reflection_metadata or {}).items():
                if meta_key.startswith(("prompt:", "raw_lm_output:")):
                    _lm_metadata[f"reflection_meta:{meta_key}"] = meta_val
                else:
                    _lm_metadata[meta_key] = meta_val

            notify_callbacks(
                self.callbacks,
                "on_proposal_end",
                make_proposal_end_event(
                    iteration=i,
                    proposed_improvements=proposed_improvements,
                    prompts=prompts,
                    raw_lm_outputs=raw_lm_outputs,
                    metadata=dict(_lm_metadata),
                ),
            )

            for component_name, new_value in proposed_improvements.items():
                self.logger.log(f"Iteration {i}: Proposed improvement for {component_name}: {new_value}")
        except Exception as e:
            self.logger.log(f"Iteration {i}: Exception during reflection/proposal: {e}")
            self.logger.log(traceback.format_exc())
            return ProposalOutput(
                proposal=None, total_evals=total_evals, trace_data=trace_data, cache_entry=cache_entry
            )

        # Skip child eval when the proposer returned no component updates (e.g. no
        # eligible proposer for the selected components). Avoids wasting budget on
        # an identical clone and prevents duplicate accepts under stagnation bonuses.
        if not proposed_improvements:
            self.logger.log(f"Iteration {i}: Empty proposal (no component updates). Skipping.")
            notify_callbacks(
                self.callbacks,
                "on_evaluation_skipped",
                EvaluationSkippedEvent(
                    iteration=i,
                    candidate_idx=ctx.curr_candidate_idx,
                    reason="empty_proposal",
                    scores=eval_curr.scores,
                    is_seed_candidate=False,
                ),
            )
            return ProposalOutput(
                proposal=None, total_evals=total_evals, trace_data=trace_data, cache_entry=cache_entry
            )

        # 4) Create child candidate, evaluate on same minibatch
        new_candidate = ctx.curr_candidate.copy()
        for component_name, new_value in proposed_improvements.items():
            assert component_name in new_candidate, f"{component_name} missing in candidate"
            new_candidate[component_name] = new_value

        notify_callbacks(
            self.callbacks,
            "on_evaluation_start",
            EvaluationStartEvent(
                iteration=i,
                candidate_idx=None,
                batch_size=len(ctx.minibatch),
                capture_traces=True,
                parent_ids=[ctx.curr_candidate_idx],
                inputs=ctx.minibatch,
                is_seed_candidate=False,
            ),
        )

        eval_after = self.adapter.evaluate(ctx.minibatch, new_candidate, capture_traces=True)
        new_scores = eval_after.scores
        new_outputs = eval_after.outputs
        total_evals += (
            eval_after.num_metric_calls if eval_after.num_metric_calls is not None else len(ctx.subsample_ids)
        )

        notify_callbacks(
            self.callbacks,
            "on_evaluation_end",
            EvaluationEndEvent(
                iteration=i,
                candidate_idx=None,
                scores=new_scores,
                has_trajectories=bool(eval_after.trajectories),
                parent_ids=[ctx.curr_candidate_idx],
                outputs=new_outputs,
                trajectories=eval_after.trajectories,
                objective_scores=eval_after.objective_scores,
                is_seed_candidate=False,
            ),
        )

        trace_data["new_subsample_scores"] = new_scores
        new_sum = sum(new_scores)
        self.experiment_tracker.log_metrics({"new_subsample_score": new_sum, "total_metric_calls": total_evals}, step=i)

        proposal = CandidateProposal(
            candidate=new_candidate,
            parent_program_ids=[ctx.curr_candidate_idx],
            subsample_indices=ctx.subsample_ids,
            subsample_scores_before=eval_curr.scores,
            subsample_scores_after=new_scores,
            eval_before=SubsampleEvaluation(
                scores=eval_curr.scores,
                outputs=eval_curr.outputs,
                objective_scores=list(eval_curr.objective_scores) if eval_curr.objective_scores else None,
                trajectories=eval_curr.trajectories,
            ),
            eval_after=SubsampleEvaluation(
                scores=new_scores,
                outputs=new_outputs,
                objective_scores=list(eval_after.objective_scores) if eval_after.objective_scores else None,
                trajectories=eval_after.trajectories,
            ),
            tag="reflective_mutation",
            metadata=_lm_metadata,
        )
        return ProposalOutput(
            proposal=proposal, total_evals=total_evals, trace_data=trace_data, cache_entry=cache_entry
        )

    def apply_proposal_output(self, output: ProposalOutput, state: GEPAState[Any, Any, Any]) -> None:
        """Apply deferred state updates from a proposal. Must be called sequentially."""
        state.increment_evals(output.total_evals)
        if output.cache_entry is not None and state.evaluation_cache is not None:
            candidate, ids, outputs, scores, obj_scores = output.cache_entry
            state.evaluation_cache.put_batch(candidate, ids, outputs, scores, obj_scores, split=TRAINSET_CACHE_SPLIT)

    def propose_output(self, state: GEPAState[Any, Any, Any]) -> ProposalOutput:
        """Run a single reflective mutation iteration, returning a :class:`ProposalOutput`.

        The caller is responsible for passing the output to
        :meth:`apply_proposal_output`.
        """
        ctx = self.prepare_proposal(state)
        state.full_program_trace[-1].update(
            {
                "selected_program_candidate": ctx.curr_candidate_idx,
                "subsample_ids": ctx.subsample_ids,
            }
        )
        return self.execute_proposal(ctx, state)

    # ------------------------------------------------------------------
    # Main proposal method (batch-based sampling/reflection/evaluation)
    # ------------------------------------------------------------------

    def propose(self, state: GEPAState[Any, Any, Any]) -> list[CandidateProposal]:
        """Run the reflective mutation pipeline and return all evaluated proposals.

        The proposer generates and minibatch-evaluates candidates; acceptance and
        selection (which to keep) are the engine's job. With the default
        ``SingleMutationSampling`` this returns at most one proposal — identical to
        the original sequential behavior.
        """
        i = state.i + 1

        # Stage 1: Sample (parent, minibatch) tasks
        tasks = self.sampling_strategy.sample_tasks(state, self.candidate_selector, self.batch_sampler, self.trainset)
        if not tasks:
            return []

        # Fire callbacks for each sampled task
        for task in tasks:
            notify_callbacks(
                self.callbacks,
                "on_candidate_selected",
                CandidateSelectedEvent(
                    iteration=i,
                    candidate_idx=task.parent_idx,
                    candidate=task.parent_candidate,
                    score=state.program_full_acceptance_scores_val_set[task.parent_idx],
                ),
            )
            notify_callbacks(
                self.callbacks,
                "on_minibatch_sampled",
                MinibatchSampledEvent(
                    iteration=i,
                    minibatch_ids=task.minibatch_ids,
                    trainset_size=len(self.trainset),
                ),
            )

        # Stage 2: Batch evaluate parents (deduplicated)
        unique_keys: dict[tuple[str, tuple], tuple[dict[str, Any], list[Any]]] = {}
        task_to_key: list[tuple[str, tuple]] = []
        for task in tasks:
            key = (_candidate_hash(task.parent_candidate), tuple(task.minibatch_ids))
            unique_keys.setdefault(key, (task.parent_candidate, task.minibatch))
            task_to_key.append(key)

        key_list = list(unique_keys.keys())
        items = [unique_keys[k] for k in key_list]

        # Fire evaluation start callbacks for each task
        for task in tasks:
            notify_callbacks(
                self.callbacks,
                "on_evaluation_start",
                EvaluationStartEvent(
                    iteration=i,
                    candidate_idx=task.parent_idx,
                    batch_size=len(task.minibatch),
                    capture_traces=True,
                    parent_ids=[p for p in state.parent_program_for_candidate[task.parent_idx] if p is not None],
                    inputs=task.minibatch,
                    is_seed_candidate=task.parent_idx == 0,
                ),
            )

        parent_evals = self._batch_evaluate(items)
        key_to_eval: dict[tuple[str, tuple], EvaluationBatch] = dict(zip(key_list, parent_evals, strict=True))

        # Fire evaluation end callbacks for each task
        for task, key in zip(tasks, task_to_key, strict=True):
            eval_curr = key_to_eval[key]
            notify_callbacks(
                self.callbacks,
                "on_evaluation_end",
                EvaluationEndEvent(
                    iteration=i,
                    candidate_idx=task.parent_idx,
                    scores=eval_curr.scores,
                    has_trajectories=bool(eval_curr.trajectories),
                    parent_ids=[p for p in state.parent_program_for_candidate[task.parent_idx] if p is not None],
                    outputs=eval_curr.outputs,
                    trajectories=eval_curr.trajectories,
                    objective_scores=eval_curr.objective_scores,
                    is_seed_candidate=task.parent_idx == 0,
                ),
            )

        total_parent_evals = sum(
            e.num_metric_calls if e.num_metric_calls is not None else len(items[idx][1])
            for idx, e in enumerate(parent_evals)
        )
        state.increment_evals(total_parent_evals)

        # Update evaluation cache for parents
        if state.evaluation_cache is not None:
            for task, key in zip(tasks, task_to_key, strict=True):
                eval_curr = key_to_eval[key]
                objective_scores_list = list(eval_curr.objective_scores) if eval_curr.objective_scores else None
                state.evaluation_cache.put_batch(
                    task.parent_candidate,
                    task.minibatch_ids,
                    eval_curr.outputs,
                    eval_curr.scores,
                    objective_scores_list,
                    split=TRAINSET_CACHE_SPLIT,
                )

        # Trace: legacy first-task keys (pre-#329 tooling compatibility) plus
        # full per-task records — multi-task iterations record every task, not
        # just the first. Tasks that get skipped later simply never receive
        # score keys.
        first_task = tasks[0]
        state.full_program_trace[-1]["selected_program_candidate"] = first_task.parent_idx
        state.full_program_trace[-1]["subsample_ids"] = first_task.minibatch_ids
        state.full_program_trace[-1]["n_tasks"] = len(tasks)
        state.full_program_trace[-1]["tasks"] = [
            {"parent_idx": task.parent_idx, "subsample_ids": list(task.minibatch_ids)} for task in tasks
        ]
        self.logger.log(
            f"Iteration {i}: Selected candidate {first_task.parent_idx} "
            f"acceptance score: {state.program_full_acceptance_scores_val_set[first_task.parent_idx]}"
        )

        self.experiment_tracker.log_metrics(
            {
                "iteration": i,
                "selected_program_candidate": first_task.parent_idx,
                "total_metric_calls": state.total_num_evals,
            },
            step=i,
        )

        # On-disk anchor (``iterations/<iteration_id>/``) for this iteration's
        # proposals, stamped on the trace entry when the engine opened the
        # slot; fall back to the legacy sequence anchor for entries that
        # predate it. Every task in the batch shares the slot, and therefore
        # the anchor.
        trace_entry = state.full_program_trace[-1]
        iteration_id = trace_entry.get("iteration_id") or str(trace_entry.get("i", 0) + 1)

        # Stage 3a: Build reflective datasets + fire pre-reflection callbacks (per task).
        # ``prepared`` holds one slot per task (None = skipped); ``jobs`` is the
        # subset that will reflect, in order, so the reflection LM can batch them.
        prepared: list[tuple[ProposalTask, EvaluationBatch, list[str], Any] | None] = []
        for task, key in zip(tasks, task_to_key, strict=True):
            eval_curr = key_to_eval[key]

            if not eval_curr.trajectories:
                self.logger.log(f"Iteration {i}: No trajectories for parent {task.parent_idx}. Skipping.")
                notify_callbacks(
                    self.callbacks,
                    "on_evaluation_skipped",
                    EvaluationSkippedEvent(
                        iteration=i,
                        candidate_idx=task.parent_idx,
                        reason="no_trajectories",
                        scores=eval_curr.scores,
                        is_seed_candidate=task.parent_idx == 0,
                    ),
                )
                prepared.append(None)
                continue

            if (
                self.skip_perfect_score
                and self.perfect_score is not None
                and all(s is not None and s >= self.perfect_score for s in eval_curr.scores)
            ):
                self.logger.log(f"Iteration {i}: All subsample scores perfect for parent {task.parent_idx}. Skipping.")
                notify_callbacks(
                    self.callbacks,
                    "on_evaluation_skipped",
                    EvaluationSkippedEvent(
                        iteration=i,
                        candidate_idx=task.parent_idx,
                        reason="all_scores_perfect",
                        scores=eval_curr.scores,
                        is_seed_candidate=task.parent_idx == 0,
                    ),
                )
                prepared.append(None)
                continue

            predictor_names = self.module_selector(
                state, eval_curr.trajectories, eval_curr.scores, task.parent_idx, task.parent_candidate
            )

            try:
                reflective_dataset = self.adapter.make_reflective_dataset(
                    task.parent_candidate, eval_curr, predictor_names
                )
                if self.reflective_dataset_enricher is not None:
                    reflective_dataset = self.reflective_dataset_enricher(
                        candidate=task.parent_candidate,
                        eval_batch=eval_curr,
                        components_to_update=predictor_names,
                        reflective_dataset=reflective_dataset,
                    )
                reflective_dataset_concrete: dict[str, list[dict[str, Any]]] = {
                    k: [dict(item) for item in v] for k, v in reflective_dataset.items()
                }
                notify_callbacks(
                    self.callbacks,
                    "on_reflective_dataset_built",
                    ReflectiveDatasetBuiltEvent(
                        iteration=i,
                        iteration_id=iteration_id,
                        candidate_idx=task.parent_idx,
                        components=predictor_names,
                        dataset=reflective_dataset_concrete,
                    ),
                )
                notify_callbacks(
                    self.callbacks,
                    "on_proposal_start",
                    ProposalStartEvent(
                        iteration=i,
                        parent_candidate=task.parent_candidate,
                        components=predictor_names,
                        reflective_dataset=reflective_dataset_concrete,
                    ),
                )
            except Exception as e:
                self.logger.log(f"Iteration {i}: Exception building reflective dataset: {e}")
                self.logger.log(traceback.format_exc())
                prepared.append(None)
                continue

            prepared.append((task, eval_curr, predictor_names, reflective_dataset))

        # Stage 3b: Reflect across all prepared tasks — one batched LM call when the
        # reflection LM supports it (litellm.batch_completion), else per task.
        # Each job carries a metadata dict for custom proposers. Both keys are
        # on-disk anchors (``iterations/<id>/``): ``iteration_id`` is this
        # proposal's own slot, ``parent_iteration_id`` the parent's.
        jobs = [(p[0].parent_candidate, p[3], p[2]) for p in prepared if p is not None]
        job_metadatas: list[Mapping[str, Any] | None] = [
            {
                "iteration_id": iteration_id,
                "parent_iteration_id": state.iteration_id_for_candidate_idx(p[0].parent_idx),
            }
            for p in prepared
            if p is not None
        ]
        batch_texts = iter(self._propose_texts_batch_safe(jobs, job_metadatas))

        # Stage 3c: Build each child candidate from its proposed component updates.
        children: list[tuple[ProposalTask, dict[str, Any], EvaluationBatch, dict[str, Any]] | None] = []
        for p in prepared:
            if p is None:
                children.append(None)
                continue
            task, eval_curr, _predictor_names, _reflective_dataset = p
            texts = next(batch_texts)
            if texts is None:
                children.append(None)
                continue
            proposed_improvements, prompts, raw_outputs, reflection_metadata = texts

            if not proposed_improvements:
                # Reflection produced no updates (e.g. every requested
                # component was missing from the reflective dataset). A child
                # would be identical to its parent: don't burn minibatch
                # metric calls evaluating it.
                self.logger.log(f"Iteration {i}: Empty proposal (no component updates). Skipping.")
                notify_callbacks(
                    self.callbacks,
                    "on_evaluation_skipped",
                    EvaluationSkippedEvent(
                        iteration=i,
                        candidate_idx=task.parent_idx,
                        reason="empty_proposal",
                        scores=eval_curr.scores,
                        is_seed_candidate=False,
                    ),
                )
                children.append(None)
                continue

            _lm_metadata: dict[str, Any] = {}
            # Stable per-proposal identifier (iteration-taskindex): downstream
            # consumers (run manifests, #346's per-proposal state anchors) can
            # key on this instead of positional inference.
            _lm_metadata["proposal_id"] = f"{i}-{len(children)}"
            for comp in proposed_improvements:
                _lm_metadata[f"prompt:{comp}"] = prompts.get(comp, "")
                _lm_metadata[f"raw_lm_output:{comp}"] = raw_outputs.get(comp, "")
            # Multi-call reflection diagnostics (e.g. ComBEE per-call
            # intermediates) flow into the proposal metadata for callbacks,
            # trackers, and the run manifest. Keys that would collide with the
            # reserved prompt:/raw_lm_output: namespaces are remapped so a
            # reflector cannot inject phantom components into proposal tables.
            for meta_key, meta_val in (reflection_metadata or {}).items():
                if meta_key.startswith(("prompt:", "raw_lm_output:")):
                    _lm_metadata[f"reflection_meta:{meta_key}"] = meta_val
                else:
                    _lm_metadata[meta_key] = meta_val

            for pname, value in proposed_improvements.items():
                self.logger.log(f"Iteration {i}: Proposed improvement for {pname}: {value}")

            notify_callbacks(
                self.callbacks,
                "on_proposal_end",
                make_proposal_end_event(
                    iteration=i,
                    proposed_improvements=proposed_improvements,
                    prompts=prompts,
                    raw_lm_outputs=raw_outputs,
                    metadata=dict(_lm_metadata),
                ),
            )

            new_candidate = task.parent_candidate.copy()
            for name, value in proposed_improvements.items():
                assert name in new_candidate, f"{name} missing in candidate"
                new_candidate[name] = value

            children.append((task, new_candidate, eval_curr, _lm_metadata))

        # Stage 4: Batch evaluate children
        valid_children = [(idx, c) for idx, c in enumerate(children) if c is not None]
        if not valid_children:
            return []

        child_items = [(c[1], c[0].minibatch) for _, c in valid_children]

        # Fire evaluation start callbacks for each child candidate (parity with
        # the pre-batch sequential path, which emitted these around the new
        # candidate's minibatch evaluation; candidate_idx is None because the
        # child is not in the candidate pool yet)
        for _, (task, _new_candidate, _eval_curr, _meta) in valid_children:
            notify_callbacks(
                self.callbacks,
                "on_evaluation_start",
                EvaluationStartEvent(
                    iteration=i,
                    candidate_idx=None,
                    batch_size=len(task.minibatch),
                    capture_traces=True,
                    parent_ids=[task.parent_idx],
                    inputs=task.minibatch,
                    is_seed_candidate=False,
                ),
            )

        child_evals = self._batch_evaluate(child_items)

        # Fire evaluation end callbacks for each child candidate
        for (_, (task, _new_candidate, _eval_curr, _meta)), child_eval in zip(valid_children, child_evals, strict=True):
            notify_callbacks(
                self.callbacks,
                "on_evaluation_end",
                EvaluationEndEvent(
                    iteration=i,
                    candidate_idx=None,
                    scores=child_eval.scores,
                    has_trajectories=bool(child_eval.trajectories),
                    parent_ids=[task.parent_idx],
                    outputs=child_eval.outputs,
                    trajectories=child_eval.trajectories,
                    objective_scores=child_eval.objective_scores,
                    is_seed_candidate=False,
                ),
            )

        total_child_evals = sum(
            e.num_metric_calls if e.num_metric_calls is not None else len(child_items[idx][1])
            for idx, e in enumerate(child_evals)
        )
        state.increment_evals(total_child_evals)

        # Update evaluation cache for children
        if state.evaluation_cache is not None:
            for (_, (task, new_candidate, _, _)), child_eval in zip(valid_children, child_evals, strict=True):
                new_obj_scores = list(child_eval.objective_scores) if child_eval.objective_scores else None
                state.evaluation_cache.put_batch(
                    new_candidate,
                    task.minibatch_ids,
                    child_eval.outputs,
                    child_eval.scores,
                    new_obj_scores,
                    split=TRAINSET_CACHE_SPLIT,
                )

        # Trace: per-task before/after scores (children is index-aligned with tasks)
        trace_tasks = state.full_program_trace[-1].get("tasks")
        if trace_tasks is not None:
            for (child_idx, (_task, _nc, eval_curr, _md)), child_eval in zip(valid_children, child_evals, strict=True):
                trace_tasks[child_idx]["subsample_scores"] = list(eval_curr.scores)
                trace_tasks[child_idx]["new_subsample_scores"] = list(child_eval.scores)

        # Log subsample scores for first task (trace compatibility)
        if valid_children:
            first_child_idx = valid_children[0][0]
            first_child = children[first_child_idx]
            if first_child is not None:
                state.full_program_trace[-1]["subsample_scores"] = key_to_eval[task_to_key[first_child_idx]].scores
                state.full_program_trace[-1]["new_subsample_scores"] = child_evals[0].scores

                subsample_before = sum(key_to_eval[task_to_key[first_child_idx]].scores)
                subsample_after = sum(child_evals[0].scores)
                self.experiment_tracker.log_metrics(
                    {
                        # pre-#329 key names, kept for existing dashboards
                        "subsample_score": subsample_before,
                        "new_subsample_score": subsample_after,
                        "subsample/before": subsample_before,
                        "subsample/after": subsample_after,
                        "total_metric_calls": state.total_num_evals,
                    },
                    step=i,
                )

        # Stage 5: Build proposals
        proposals: list[CandidateProposal] = []
        for (_, (task, new_candidate, eval_curr, _lm_metadata)), child_eval in zip(
            valid_children, child_evals, strict=True
        ):
            proposal = CandidateProposal(
                candidate=new_candidate,
                parent_program_ids=[task.parent_idx],
                subsample_indices=task.minibatch_ids,
                subsample_scores_before=eval_curr.scores,
                subsample_scores_after=child_eval.scores,
                eval_before=SubsampleEvaluation(
                    scores=eval_curr.scores,
                    outputs=eval_curr.outputs,
                    objective_scores=list(eval_curr.objective_scores) if eval_curr.objective_scores else None,
                    trajectories=eval_curr.trajectories,
                ),
                eval_after=SubsampleEvaluation(
                    scores=child_eval.scores,
                    outputs=child_eval.outputs,
                    objective_scores=list(child_eval.objective_scores) if child_eval.objective_scores else None,
                    trajectories=child_eval.trajectories,
                ),
                tag="reflective_mutation",
                metadata=_lm_metadata,
            )
            proposals.append(proposal)

        return proposals
