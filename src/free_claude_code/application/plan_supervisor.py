"""Plan supervision for the Auto-Prompter.

The supervisor treats an active coding session as a running program and tracks the
plan/phases/milestones it is following. After every stop it asks the configured
Auto-Prompter model whether milestones/phases are complete. It only stops automatic
continuation when the whole plan is complete (or an optional iteration cap is reached).
"""

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import cast

from loguru import logger

from free_claude_code.application.code_sessions.models import CodeItem
from free_claude_code.core.json_types import load_json_value

# ------------------------------------------------------------------
# Plan action semantics decide_after_stop can return. These are also
# included in the assessment JSON payload returned by the plan model.
# ------------------------------------------------------------------

PLAN_ACTION_CONTINUE = "continue"
PLAN_ACTION_RETRY_DIFFERENT = "retry_different"
PLAN_ACTION_FIX_ERRORS = "fix_errors"
PLAN_ACTION_STOP = "stop"

_DONE_KEYWORDS = (
    "completed",
    "complete",
    "finished",
    "implemented",
    "resolved",
    "fixed",
    "shipped",
    "done",
)
_MAX_PLAN_PHASES = 20
_MAX_MILESTONES_PER_PHASE = 50
_SUMMARY_MAX_CHARS = 6000
_RUN_OUTPUT_MAX_CHARS = 4000
_DEFAULT_CONTINUATION_MAX_WORDS = 200
_PLAN_MODEL_TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True, slots=True)
class PlanDiscoveryInput:
    """Evidence used to discover or refresh a plan for one session."""

    session_id: str
    title: str
    run_text: str = ""
    items: Sequence[CodeItem] = ()


@dataclass(frozen=True, slots=True)
class PlanMilestone:
    id: str
    title: str
    description: str = ""
    done: bool = False


@dataclass(frozen=True, slots=True)
class PlanPhase:
    id: str
    title: str
    milestones: tuple[PlanMilestone, ...] = ()


@dataclass(frozen=True, slots=True)
class PlanState:
    plan_id: str
    session_id: str
    title: str
    summary: str
    phases: tuple[PlanPhase, ...] = ()
    discovered_at: float = 0.0
    updated_at: float = 0.0
    complete: bool = False
    needs_user_input: bool = False
    question: str | None = None


@dataclass(frozen=True, slots=True)
class PlanDecision:
    session_id: str
    continue_: bool
    complete: bool
    message: str | None = None
    reason: str | None = None
    plan: PlanState | None = None
    needs_user_input: bool = False
    question: str | None = None
    action: str = PLAN_ACTION_CONTINUE


class PlanSupervisor:
    """Decides whether automatic plan continuation should continue or stop."""

    def __init__(
        self,
        *,
        model_text: Callable[[str], Awaitable[str]] | None = None,
        discovery_mode: str = "ask_model",
        max_iterations: int = 0,
    ) -> None:
        if discovery_mode not in {"ask_model", "read_items", "ask_user"}:
            raise ValueError(
                "discovery_mode must be 'ask_model', 'read_items', or 'ask_user'"
            )
        self._model_text = model_text
        self._discovery_mode = discovery_mode
        # 0 means unlimited continuation turns; positive values cap autonomous loops.
        self._max_iterations = max_iterations
        self._plans: dict[str, PlanState] = {}
        self._iteration_counts: dict[str, int] = {}

    @property
    def discovery_mode(self) -> str:
        return self._discovery_mode

    @property
    def max_iterations(self) -> int | None:
        return self._max_iterations if self._max_iterations != 0 else None

    def get_plan(self, session_id: str) -> PlanState | None:
        return self._plans.get(session_id)

    def reset_plan(self, session_id: str) -> None:
        _ = self._plans.pop(session_id, None)
        _ = self._iteration_counts.pop(session_id, None)

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    async def discover_plan(
        self,
        input: PlanDiscoveryInput,
        *,
        model_text: Callable[[str], Awaitable[str]] | None = None,
    ) -> PlanState:
        """Return the known plan, discovering one if none exists."""
        now = time.monotonic()
        existing = self._plans.get(input.session_id)
        if existing is not None and not existing.complete:
            return existing

        summary = self._build_session_summary(input)
        if self._discovery_mode == "ask_user":
            state = PlanState(
                plan_id=input.session_id,
                session_id=input.session_id,
                title=input.title if len(input.title) > 0 else "Active plan",
                summary="Awaiting user-specified plan",
                needs_user_input=True,
                question=(
                    "What plan, phases, and milestones is the active program following? "
                    "Reply with the plan so automatic continuation can proceed."
                ),
            )
        else:
            if self._discovery_mode == "ask_model":
                prompt = self._plan_discovery_prompt(input.title, summary)
                text = await self._ask_model_text(prompt, model_text=model_text)
                state = _parse_plan_state(input.session_id, input.title, summary, text)
                if state is None:
                    logger.warning(
                        "Plan supervisor: could not parse model plan for session {}; "
                        "falling back to item-based discovery",
                        input.session_id,
                    )
                    state = self._plan_from_items(input)
            else:
                state = self._plan_from_items(input)

        state = replace(
            state,
            session_id=input.session_id,
            plan_id=input.session_id,
            title=input.title if len(input.title) > 0 else state.title,
            summary=state.summary if len(state.summary) > 0 else summary,
            discovered_at=now,
            updated_at=now,
        )
        self._plans[input.session_id] = state
        _ = self._iteration_counts.setdefault(input.session_id, 0)
        return state

    def _build_session_summary(self, input: PlanDiscoveryInput) -> str:
        parts: list[str] = [
            f"Session: {input.title}",
            f"Session id: {input.session_id}",
        ]
        if len(input.run_text.strip()) > 0:
            parts.append(f"Latest run output: {self._truncate(input.run_text, 2000)}")

        for item in list(input.items)[-12:]:
            text = item.title + "\n" + item.text
            if len(text.strip()) > 0:
                parts.append(
                    f"Item {item.id} [{item.kind}] complete={item.complete}: "
                    f"{self._truncate(text, 1000)}"
                )

        return "\n\n".join(parts)[:_SUMMARY_MAX_CHARS]

    def _plan_from_items(self, input: PlanDiscoveryInput) -> PlanState:
        milestones: list[PlanMilestone] = []
        for index, item in enumerate(
            list(input.items)[:_MAX_MILESTONES_PER_PHASE], start=1
        ):
            title = item.title if len(item.title) > 0 else f"Milestone {index}"
            text = item.title + "\n" + item.text
            done = item.complete or any(
                keyword in text.lower() for keyword in _DONE_KEYWORDS
            )
            milestones.append(
                PlanMilestone(
                    id=f"milestone-{index}",
                    title=title[:120],
                    description=self._truncate(text, 500),
                    done=done,
                )
            )

        if len(milestones) == 0:
            milestones.append(
                PlanMilestone(
                    id="milestone-1",
                    title="Continue active coding task",
                    description=(
                        input.run_text if len(input.run_text) > 0 else input.title
                    ),
                    done=False,
                )
            )

        phase = PlanPhase(
            id="phase-1", title="Active work", milestones=tuple(milestones)
        )
        return PlanState(
            plan_id=input.session_id,
            session_id=input.session_id,
            title=input.title if len(input.title) > 0 else "Active plan",
            summary="Discovered from code-session items",
            phases=(phase,),
        )

    # ------------------------------------------------------------------
    # Per-stop decision
    # ------------------------------------------------------------------

    async def decide_after_stop(
        self,
        session_id: str,
        *,
        run_outcome: str,
        discovery_input: PlanDiscoveryInput | None = None,
        model_text: Callable[[str], Awaitable[str]] | None = None,
    ) -> PlanDecision:
        """Assess the latest completed stop and return continue or stop.

        ``run_outcome`` is the public stream text produced by the last run. The
        supervisor only returns ``continue_=True`` when the plan is not yet complete;
        it returns ``continue_=False`` when the plan is complete, needs user input,
        or reaches the iteration cap.
        """
        plan = self._plans.get(session_id)
        if plan is None:
            if discovery_input is None:
                raise ValueError(
                    "discovery_input is required for the first plan decision"
                )
            plan = await self.discover_plan(discovery_input, model_text=model_text)

        if plan.needs_user_input:
            return PlanDecision(
                session_id=session_id,
                continue_=False,
                complete=False,
                reason="plan_needs_user_input",
                question=plan.question,
                plan=plan,
                needs_user_input=True,
                action=PLAN_ACTION_STOP,
            )
        if plan.complete:
            return PlanDecision(
                session_id=session_id,
                continue_=False,
                complete=True,
                reason="plan_complete",
                plan=plan,
                action=PLAN_ACTION_STOP,
            )

        max_iterations = self.max_iterations
        count = self._iteration_counts.get(session_id, 0)
        if max_iterations is not None and count >= max_iterations:
            return PlanDecision(
                session_id=session_id,
                continue_=False,
                complete=False,
                reason="iteration_cap_reached",
                plan=plan,
                action=PLAN_ACTION_STOP,
            )

        assessment: dict[str, object] | None = None
        if model_text is not None or self._model_text is not None:
            text = await self._ask_model_text(
                self._plan_assessment_prompt(plan, run_outcome),
                model_text=model_text,
            )
            assessment = _parse_plan_assessment(text)

        plan = self._apply_assessment(plan, assessment)
        self._plans[session_id] = plan
        self._iteration_counts[session_id] = count + 1

        model_complete = bool(
            assessment is not None and assessment.get("plan_complete")
        )
        all_done = _all_phases_complete(plan)
        if model_complete and (all_done or len(plan.phases) == 0):
            return PlanDecision(
                session_id=session_id,
                continue_=False,
                complete=True,
                reason="plan_complete",
                plan=plan,
                action=PLAN_ACTION_STOP,
            )

        continuation_value = _string_value(
            assessment.get("continuation") if assessment is not None else None
        )
        continuation = (
            continuation_value
            if continuation_value is not None
            else self._default_continuation_message(plan)
        )
        action_value = _string_value(
            assessment.get("action") if assessment is not None else None
        )
        action = action_value if action_value is not None else PLAN_ACTION_CONTINUE
        if isinstance(action, str) and action not in {
            PLAN_ACTION_CONTINUE,
            PLAN_ACTION_RETRY_DIFFERENT,
            PLAN_ACTION_FIX_ERRORS,
            PLAN_ACTION_STOP,
        }:
            action = PLAN_ACTION_CONTINUE
        return PlanDecision(
            session_id=session_id,
            continue_=True,
            complete=False,
            message=continuation,
            reason="plan_incomplete",
            plan=plan,
            action=action,
        )

    def _apply_assessment(
        self,
        plan: PlanState,
        assessment: dict[str, object] | None,
    ) -> PlanState:
        completed_milestone_ids = _string_set(
            assessment.get("completed_milestone_ids")
            if assessment is not None
            else None
        )
        completed_phase_ids = _string_set(
            assessment.get("completed_phase_ids") if assessment is not None else None
        )

        new_phases: list[PlanPhase] = []
        for phase in plan.phases:
            phase_manual_done = phase.id in completed_phase_ids
            new_milestones: list[PlanMilestone] = []
            for milestone in phase.milestones:
                milestone_done = (
                    milestone.done
                    or milestone.id in completed_milestone_ids
                    or phase_manual_done
                )
                new_milestones.append(replace(milestone, done=milestone_done))
            new_phases.append(replace(phase, milestones=tuple(new_milestones)))

        return replace(plan, phases=tuple(new_phases), updated_at=time.monotonic())

    # ------------------------------------------------------------------
    # Model interaction
    # ------------------------------------------------------------------

    async def _ask_model_text(
        self,
        prompt: str,
        *,
        model_text: Callable[[str], Awaitable[str]] | None = None,
    ) -> str | None:
        ask_model = model_text if model_text is not None else self._model_text
        if ask_model is None:
            return None
        try:
            return await asyncio.wait_for(
                ask_model(prompt), timeout=_PLAN_MODEL_TIMEOUT_SECONDS
            )
        except Exception as exc:  # keep planning resilient to model failures
            logger.warning(
                "Plan supervisor: plan model request failed ({}); using heuristics",
                type(exc).__name__,
            )
            return None

    # ------------------------------------------------------------------
    # Prompts
    # ------------------------------------------------------------------

    def _plan_discovery_prompt(self, title: str, summary: str) -> str:
        return (
            "You are a planning assistant. Inspect the following session evidence ONLY. "
            "Do not run shell commands or tools. Identify the coding plan that the active "
            "program is following, including phases and milestones.\n\n"
            "Return ONLY a JSON object with fields: plan_id, title, summary, phases. "
            "Each phase has id, title, milestones. Each milestone has id, title, "
            "description, done (boolean). Mark done only when the evidence clearly shows "
            "completion. If no plan is identifiable, return one phase named 'Active work' "
            "with one milestone named 'Continue current task' and done false.\n\n"
            f"Session title: {title}\n\nSession evidence:\n{summary}"
        )

    def _plan_assessment_prompt(self, plan: PlanState, run_outcome: str) -> str:
        phases_json = []
        for phase in plan.phases:
            milestones_json = [
                {
                    "id": milestone.id,
                    "title": milestone.title,
                    "description": milestone.description,
                    "done": milestone.done,
                }
                for milestone in phase.milestones
            ]
            phases_json.append(
                {"id": phase.id, "title": phase.title, "milestones": milestones_json}
            )

        return (
            "You are a plan supervisor. Inspect the latest run outcome and update the plan "
            "below. Do not run shell commands or tools. Return ONLY a JSON object with "
            "fields: action, completed_milestone_ids, completed_phase_ids, plan_complete, "
            "continuation. action must be one of: "
            "'continue' - proceed to the next incomplete milestone, "
            "'retry_different' - the last approach failed or is stuck; try a different approach, "
            "'fix_errors' - the output contains errors that must be fixed before continuing, "
            "'stop' - the plan is complete (all phases/milestones done). Mark plan_complete true "
            "only when every phase/milestone is done. If the plan is incomplete, continuation "
            "must be a short instruction (under 200 words) telling the coder how to continue "
            "the next incomplete milestone.\n\n"
            f"Current plan: {json_list(phases_json)}\n\n"
            f"Latest run outcome: {self._truncate(run_outcome, _RUN_OUTPUT_MAX_CHARS)}"
        )

    def _default_continuation_message(self, plan: PlanState) -> str:
        remaining = [
            f"{phase.title}: {milestone.title}"
            for phase in plan.phases
            for milestone in phase.milestones
            if not milestone.done
        ]
        if len(remaining) == 0:
            return "No remaining plan milestones."

        text = (
            "Continue the plan. Remaining milestones: "
            + "; ".join(remaining[:12])
            + ". Complete each milestone in order, then report plan completion."
        )
        return self._cap_words(text, _DEFAULT_CONTINUATION_MAX_WORDS)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _truncate(text: str, max_chars: int) -> str:
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 3].rstrip() + "..."

    @staticmethod
    def _cap_words(text: str, max_words: int) -> str:
        words = text.split()
        if len(words) <= max_words:
            return text
        return " ".join(words[:max_words]) + "..."


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text[3:]
        if text.startswith("json"):
            text = text[4:]
        if text.endswith("```"):
            text = text[:-3]
    return text.strip()


def json_list(value: object) -> str:
    import json

    return json.dumps(value, ensure_ascii=False)


def _fallback(value: object, default: object) -> object:
    return value if bool(value) else default


def _parse_plan_state(
    session_id: str, title: str, summary: str, text: str | None
) -> PlanState | None:
    if text is None or len(text) == 0:
        return None
    try:
        payload = load_json_value(_strip_code_fence(text))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    payload_mapping = cast(Mapping[str, object], payload)

    phases: list[PlanPhase] = []
    for phase_index, phase in enumerate(
        _list_value(payload_mapping.get("phases"))[:_MAX_PLAN_PHASES], start=1
    ):
        if not isinstance(phase, dict):
            continue
        phase_mapping = cast(Mapping[str, object], phase)
        milestones: list[PlanMilestone] = []
        for milestone_index, milestone in enumerate(
            _list_value(phase_mapping.get("milestones"))[:_MAX_MILESTONES_PER_PHASE],
            start=1,
        ):
            if not isinstance(milestone, dict):
                continue
            milestone_mapping = cast(Mapping[str, object], milestone)
            milestones.append(
                PlanMilestone(
                    id=str(
                        _fallback(
                            milestone_mapping.get("id"),
                            f"{phase_index}-{milestone_index}",
                        )
                    ),
                    title=str(
                        _fallback(
                            milestone_mapping.get("title"),
                            f"Milestone {milestone_index}",
                        )
                    )[:120],
                    description=str(
                        _fallback(milestone_mapping.get("description"), "")
                    )[:500],
                    done=bool(milestone_mapping.get("done")),
                )
            )
        phases.append(
            PlanPhase(
                id=str(_fallback(phase_mapping.get("id"), f"phase-{phase_index}")),
                title=str(
                    _fallback(phase_mapping.get("title"), f"Phase {phase_index}")
                )[:120],
                milestones=tuple(milestones),
            )
        )

    if len(phases) == 0:
        phases = [
            PlanPhase(
                id="phase-1",
                title="Active work",
                milestones=(
                    PlanMilestone(
                        id="milestone-1",
                        title="Continue current task",
                        description="",
                        done=False,
                    ),
                ),
            ),
        ]

    return PlanState(
        plan_id=session_id,
        session_id=session_id,
        title=str(_fallback(payload_mapping.get("title"), title))[:120],
        summary=str(_fallback(payload_mapping.get("summary"), summary))[:1000],
        phases=tuple(phases),
    )


def _parse_plan_assessment(text: str | None) -> dict[str, object] | None:
    if text is None or len(text) == 0:
        return None
    try:
        payload = load_json_value(_strip_code_fence(text))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    payload_mapping = cast(Mapping[str, object], payload)

    return {
        "completed_milestone_ids": _string_list(
            payload_mapping.get("completed_milestone_ids")
        ),
        "completed_phase_ids": _string_list(payload_mapping.get("completed_phase_ids")),
        "plan_complete": bool(payload_mapping.get("plan_complete")),
        "continuation": _string_value(payload_mapping.get("continuation")),
        "action": (
            _string_value(payload_mapping.get("action"))
            if _string_value(payload_mapping.get("action")) is not None
            else PLAN_ACTION_CONTINUE
        ),
    }


def _list_value(value: object) -> list[object]:
    return cast(list[object], value) if isinstance(value, list) else []


def _string_list(value: object) -> list[str]:
    return [str(item) for item in _list_value(value) if bool(item)]


def _string_set(value: object) -> set[str]:
    return set(_string_list(value))


def _string_value(value: object) -> str | None:
    return value.strip() if isinstance(value, str) and len(value.strip()) > 0 else None


def _all_phases_complete(plan: PlanState) -> bool:
    if len(plan.phases) == 0:
        return False
    return all(
        len(phase.milestones) > 0
        and all(milestone.done for milestone in phase.milestones)
        for phase in plan.phases
    )
