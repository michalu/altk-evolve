"""Guideline quality: evidence the generator sees, what it may return, and what gets stored."""

import json
import logging
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from altk_evolve.config.guideline_runtime import GuidelineRuntime
from altk_evolve.llm.conflict_resolution.conflict_resolution import get_update_entities_messages, resolve_conflicts
from altk_evolve.llm.guidelines.guidelines import (
    generate_guidelines,
    parse_guideline_response,
    parse_openai_agents_trajectory,
    render_tools_catalog,
)
from altk_evolve.processing.models import TrajectoryOutcome
from altk_evolve.schema.conflict_resolution import SimpleEntity
from altk_evolve.schema.core import RecordedEntity
from altk_evolve.schema.guidelines import EvidencedGuideline, EvidencedGuidelineGenerationResponse

pytestmark = pytest.mark.unit

_GUIDELINE = {
    "content": "Filter capped monitoring results",
    "rationale": "A capped list hides objects",
    "category": "recovery",
    "trigger": "A monitoring tool returns exactly 25 rows",
}


def _response(payload) -> MagicMock:
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = payload if isinstance(payload, str) else json.dumps(payload)
    return response


# ----------------------------------------------------------------------------- parsing


class TestMalformedItemsDoNotDiscardTheResponse:
    def test_valid_items_survive_a_malformed_neighbour(self, caplog):
        payload = {"guidelines": [_GUIDELINE, {"contnet": "garbled key", "category": "strategy"}, {**_GUIDELINE, "content": "Second"}]}
        with caplog.at_level(logging.WARNING):
            guidelines = parse_guideline_response(json.dumps(payload), "standard")
        assert [g.content for g in guidelines] == ["Filter capped monitoring results", "Second"]
        assert "Dropping malformed standard guideline #1" in caplog.text

    def test_salvage_also_applies_to_a_bare_array(self):
        guidelines = parse_guideline_response(json.dumps([_GUIDELINE, {"bad": 1}]), "standard")
        assert [g.content for g in guidelines] == ["Filter capped monitoring results"]

    def test_no_valid_item_still_returns_none(self):
        assert parse_guideline_response(json.dumps({"guidelines": [{"bad": 1}]}), "standard") is None

    def test_salvage_uses_the_requested_item_schema(self):
        payload = {"guidelines": [{**_GUIDELINE, "evidence_steps": [2], "scope": "durable"}, {"bad": 1}]}
        guidelines = parse_guideline_response(json.dumps(payload), "standard", EvidencedGuidelineGenerationResponse)
        assert isinstance(guidelines[0], EvidencedGuideline) and guidelines[0].evidence_steps == [2]


# ----------------------------------------------------------------------------- conflict resolution


def _entity(id_, content, **metadata) -> RecordedEntity:
    return RecordedEntity(id=id_, type="guideline", content=content, metadata=metadata, created_at=datetime.now())


@patch("altk_evolve.llm.conflict_resolution.conflict_resolution.completion")
def test_add_stores_the_original_content_byte_for_byte(mock_completion):
    original = "Compute size as FPAGES × page size"
    new = _entity("new_1", original, trigger="Sizing a REORG")
    mock_completion.return_value = _response(
        {"entities": [{"id": "new_1", "type": "guideline", "content": "Compute size as FPAGES \x196 page size", "event": "ADD"}]}
    )
    [update] = resolve_conflicts([], [new])
    assert update.event == "ADD"
    assert update.content == original
    assert update.metadata == {"trigger": "Sizing a REORG"}


def test_guideline_context_is_shown_and_read_only():
    stored = _entity(
        "0", "Filter capped results", trigger="Exactly 25 rows", category="recovery", task_description="List tables", other="x"
    )
    [simple] = SimpleEntity.from_recorded_entities([stored])
    assert simple.context == {"trigger": "Exactly 25 rows", "category": "recovery", "task_description": "List tables"}

    prompt = get_update_entities_messages([simple], [])
    assert '"trigger": "Exactly 25 rows"' in prompt
    assert '"other"' not in prompt
    assert "lessons that tell an AI agent" in prompt  # the guideline few-shot prompt
    assert "likes to play cricket" not in prompt


def test_non_guideline_entities_keep_the_default_prompt_and_no_context():
    fact = RecordedEntity(id="0", type="fact", content="Name is John", metadata={"trigger": "x"}, created_at=datetime.now())
    [simple] = SimpleEntity.from_recorded_entities([fact])
    assert simple.context is None
    prompt = get_update_entities_messages([simple], [])
    assert "likes to play cricket" in prompt
    assert '"context"' not in prompt


# ----------------------------------------------------------------------------- trajectory rendering

_PARALLEL = [
    {"role": "user", "content": "Check tablespaces and bufferpools"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "tbsp", "arguments": "{}"}},
            {"id": "c2", "type": "function", "function": {"name": "bp", "arguments": "{}"}},
        ],
    },
    {"role": "tool", "tool_call_id": "c2", "content": "BP rows"},
    {"role": "tool", "tool_call_id": "c1", "content": "TBSP rows"},
    {"role": "assistant", "content": "Both look healthy."},
]


def test_tool_results_are_ignored_unless_enabled():
    rendered = parse_openai_agents_trajectory(_PARALLEL, options=GuidelineRuntime())
    assert "Observation" not in rendered["trajectory_summary"]
    assert rendered["num_steps"] == 3


def test_observations_follow_the_call_they_answer():
    rendered = parse_openai_agents_trajectory(_PARALLEL, options=GuidelineRuntime(trajectory_include_tool_results=True))
    assert rendered["steps_list"] == [
        "**Step 1 - Action:**\ntbsp()",
        "**Step 2 - Observation (tbsp):**\nTBSP rows",
        "**Step 3 - Action:**\nbp()",
        "**Step 4 - Observation (bp):**\nBP rows",
        "**Step 5 - Reasoning:**\nBoth look healthy.",
    ]
    assert rendered["num_steps"] == 5


def test_a_truncated_observation_says_how_much_is_missing():
    messages = [_PARALLEL[0], _PARALLEL[1], {"role": "tool", "tool_call_id": "c1", "content": "x" * 150}]
    options = GuidelineRuntime(trajectory_include_tool_results=True, trajectory_max_step_chars=100)
    summary = parse_openai_agents_trajectory(messages, options=options)["trajectory_summary"]
    assert "[... 50 more characters omitted]" in summary


def test_tools_catalog_lists_names_and_first_description_line():
    catalog = render_tools_catalog(
        [{"type": "function", "function": {"name": "execute_safe_sql", "description": "Run read-only SQL.\nMore."}}, {"name": "kb_search"}]
    )
    assert catalog == "- execute_safe_sql: Run read-only SQL.\n- kb_search"


# ----------------------------------------------------------------------------- generation


@pytest.fixture
def llm():
    with (
        patch("altk_evolve.llm.guidelines.guidelines.completion") as mock_completion,
        patch("altk_evolve.llm.guidelines.guidelines.supports_response_schema", return_value=False),
        patch("altk_evolve.llm.guidelines.guidelines.get_supported_openai_params", return_value=[]),
    ):
        yield mock_completion


def _prompt(mock_completion) -> str:
    return mock_completion.call_args.kwargs["messages"][-1]["content"]


def test_evidence_filter_keeps_only_durable_cited_guidelines(llm):
    llm.return_value = _response(
        {
            "guidelines": [
                {**_GUIDELINE, "content": "durable", "evidence_steps": [1, 99], "scope": "durable"},
                {**_GUIDELINE, "content": "uncited", "evidence_steps": [], "scope": "durable"},
                {**_GUIDELINE, "content": "out of range", "evidence_steps": [99], "scope": "durable"},
                {**_GUIDELINE, "content": "auth glitch", "evidence_steps": [1], "scope": "environment"},
                {**_GUIDELINE, "content": "guess", "evidence_steps": [1], "scope": "hypothesis"},
            ]
        }
    )
    options = GuidelineRuntime(guidelines_require_evidence=True, trajectory_include_tool_results=True)
    [result] = generate_guidelines(_PARALLEL, options=options)
    assert [(g.content, g.evidence_steps) for g in result.guidelines] == [("durable", [1])]
    prompt = _prompt(llm)
    assert '"evidence_steps"' in prompt and "Only durable guidelines are kept" in prompt
    assert '"Observation" is what a tool returned' in prompt


def test_without_the_flag_guidelines_need_no_citation(llm):
    llm.return_value = _response({"guidelines": [_GUIDELINE]})
    [result] = generate_guidelines(_PARALLEL, options=GuidelineRuntime())
    assert len(result.guidelines) == 1
    assert "evidence_steps" not in _prompt(llm)


def test_tools_and_task_override_reach_the_prompt(llm):
    llm.return_value = _response({"guidelines": []})
    [result] = generate_guidelines(
        _PARALLEL,
        options=GuidelineRuntime(),
        tools=[{"name": "execute_safe_sql", "description": "Run SQL"}],
        task_description="Verify the bufferpool change",
    )
    prompt = _prompt(llm)
    assert "# Available Tools" in prompt and "- execute_safe_sql: Run SQL" in prompt
    assert "**Task:** Verify the bufferpool change" in prompt
    assert result.task_description == "Verify the bufferpool change"


def test_outcome_prompt_forbids_answer_layout_lessons_and_allows_empty_failure(llm):
    llm.return_value = _response({"guidelines": []})
    generate_guidelines(_PARALLEL, options=GuidelineRuntime(), outcome=TrajectoryOutcome(success=False, detail="Missing section"))
    prompt = _prompt(llm)
    assert "Do not write guidelines about the layout of the final answer" in prompt
    assert "only about how the answer was presented" in prompt


def test_processor_passes_tools_and_task_description(monkeypatch):
    from altk_evolve.processing.builtin import GuidelineConfig, GuidelineProcessor
    from altk_evolve.processing.models import ProcessorContext, Trajectory

    seen = {}

    def fake(messages, **kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr("altk_evolve.llm.guidelines.guidelines.generate_guidelines", fake)
    processor = GuidelineProcessor.from_config(GuidelineConfig(guidelines_model="m"))
    trajectory = Trajectory(messages=_PARALLEL, tools=[{"name": "t"}], task_description="Later turn")
    processor.process(trajectory, context=ProcessorContext("op"))
    assert seen["tools"] == [{"name": "t"}] and seen["task_description"] == "Later turn"


def test_evidence_fields_are_required_in_the_response_schema():
    """Optional fields let a constrained-decoding model omit them, and the guideline is then dropped as uncited."""
    required = EvidencedGuidelineGenerationResponse.model_json_schema()["$defs"]["EvidencedGuideline"]["required"]
    assert {"evidence_steps", "scope"} <= set(required)


def test_follow_up_user_messages_render_as_user_steps_only_when_enabled():
    messages = [
        {"role": "user", "content": "Show idle connections"},
        {"role": "assistant", "content": "Here they are."},
        {"role": "user", "content": "Now disconnect them"},
    ]
    assert "User" not in parse_openai_agents_trajectory(messages, options=GuidelineRuntime())["trajectory_summary"]
    rendered = parse_openai_agents_trajectory(messages, options=GuidelineRuntime(trajectory_include_user_messages=True))
    assert rendered["task_instruction"] == "Show idle connections"
    assert rendered["steps_list"] == ["**Step 1 - Reasoning:**\nHere they are.", "**Step 2 - User:**\nNow disconnect them"]


def test_a_sub_agent_result_is_not_moved_in_front_of_its_own_work():
    messages = [
        {"role": "user", "content": "Analyse storage"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "s", "type": "function", "function": {"name": "space_agent", "arguments": "{}"}}],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "i", "type": "function", "function": {"name": "REORGCHK", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "i", "content": "inner rows"},
        {"role": "tool", "tool_call_id": "s", "content": "sub-agent report"},
    ]
    rendered = parse_openai_agents_trajectory(messages, options=GuidelineRuntime(trajectory_include_tool_results=True))
    assert [s.split("\n")[0] for s in rendered["steps_list"]] == [
        "**Step 1 - Action:**",
        "**Step 2 - Action:**",
        "**Step 3 - Observation (REORGCHK):**",
        "**Step 4 - Observation (space_agent):**",
    ]


def test_missing_evidence_fields_are_requested_once_instead_of_dropping_the_guideline(llm):
    first = {
        "guidelines": [{**_GUIDELINE, "content": "cited", "evidence_steps": [1], "scope": "durable"}, {**_GUIDELINE, "content": "uncited"}]
    }
    llm.side_effect = [_response(first), _response({"items": [{"index": 1, "evidence_steps": [2], "scope": "durable"}]})]
    options = GuidelineRuntime(guidelines_require_evidence=True, trajectory_include_tool_results=True)
    [result] = generate_guidelines(_PARALLEL, options=options)
    assert [(g.content, g.evidence_steps) for g in result.guidelines] == [("cited", [1]), ("uncited", [2])]
    assert llm.call_count == 2
    assert '"evidence_steps" and "scope"' in llm.call_args.kwargs["messages"][-1]["content"]


def test_performed_by_is_kept_and_defaults_to_any(llm):
    first = {
        "guidelines": [
            {**_GUIDELINE, "content": "labelled", "evidence_steps": [1], "scope": "durable", "performed_by": "user"},
            {**_GUIDELINE, "content": "unlabelled", "evidence_steps": [1], "scope": "durable"},
            {**_GUIDELINE, "content": "uncited", "performed_by": "agent"},
        ]
    }
    llm.side_effect = [_response(first), _response({"items": [{"index": 2, "evidence_steps": [2], "scope": "durable"}]})]
    options = GuidelineRuntime(guidelines_require_evidence=True, trajectory_include_tool_results=True)
    [result] = generate_guidelines(_PARALLEL, options=options)
    # The evidence follow-up does not ask for performed_by again; the first answer's value survives it.
    assert [(g.content, g.performed_by) for g in result.guidelines] == [("labelled", "user"), ("unlabelled", "any"), ("uncited", "agent")]


def test_generation_prompt_asks_for_performed_by_and_the_default_performer():
    from altk_evolve.llm.guidelines.guidelines import _GENERATE_GUIDELINES_TEMPLATE

    with_evidence = _GENERATE_GUIDELINES_TEMPLATE.render(task_instruction="t", trajectory_summary="s", require_evidence=True)
    without = _GENERATE_GUIDELINES_TEMPLATE.render(task_instruction="t", trajectory_summary="s", require_evidence=False)
    assert "performed_by" in with_evidence
    assert "performed_by" not in without
    assert "or do not say who runs it, run it yourself" in with_evidence


def test_a_string_encoded_guidelines_array_is_decoded():
    payload = {"guidelines": json.dumps([_GUIDELINE])}
    assert [g.content for g in parse_guideline_response(json.dumps(payload), "standard")] == ["Filter capped monitoring results"]


def test_an_unparseable_response_is_retried_once(llm):
    broken = '{"guidelines": "[{\\"content\\": \\"x\\"]]"}'
    llm.side_effect = [_response(broken), _response({"guidelines": [_GUIDELINE]})]
    [result] = generate_guidelines(_PARALLEL, options=GuidelineRuntime())
    assert [g.content for g in result.guidelines] == ["Filter capped monitoring results"]
    assert llm.call_count == 2 and "not valid JSON" in llm.call_args.kwargs["messages"][-1]["content"]


# =============================================================================
# Contradicting guidelines
# =============================================================================


def test_guideline_context_shows_the_source_outcome():
    stored = _entity("0", "Accept the user's reported result", trigger="User reports a change", evidence="success")
    [simple] = SimpleEntity.from_recorded_entities([stored])
    assert simple.context == {"trigger": "User reports a change", "evidence": "success"}


def test_conflict_prompt_resolves_opposite_actions_and_does_not_teach_one_side():
    prompt = get_update_entities_messages([SimpleEntity.from_recorded_entities([_entity("0", "x", trigger="t")])[0]], [])
    # The few-shot examples used to model "do not confirm success on the user's word alone",
    # which is a behavior, not a merge decision, and the generator copied it into memory.
    assert "user's word alone" not in prompt
    assert "Never keep both" in prompt
    assert "Never leave the memory telling the agent two opposite things" in prompt
    assert '"evidence" says whether the lesson comes from a successful attempt' in prompt


def test_generation_prompt_forbids_rules_the_evaluation_criticises():
    from altk_evolve.llm.guidelines.guidelines import _GENERATE_GUIDELINES_TEMPLATE

    with_outcome = _GENERATE_GUIDELINES_TEMPLATE.render(
        task_instruction="t", num_steps=1, trajectory_summary="s", outcome=TrajectoryOutcome(success=False), max_guidelines=3
    )
    without_outcome = _GENERATE_GUIDELINES_TEMPLATE.render(task_instruction="t", num_steps=1, trajectory_summary="s")

    assert "Never return a guideline that tells the agent to do what the evaluation criticises" in with_outcome
    assert "at most about 400 characters" in with_outcome
    # Without an evaluation there is nothing to contradict; that prompt stays as it was.
    assert "evaluation criticises" not in without_outcome
