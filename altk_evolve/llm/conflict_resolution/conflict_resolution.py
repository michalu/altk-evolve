from altk_evolve.telemetry import traced
import json
import logging
import os

from jinja2 import Template
from altk_evolve.config.llm import LLMSettings, llm_settings
from altk_evolve.hooks.manager import dispatch_llm_pre_call, hooks_active
from altk_evolve.hooks.types import HookType
from altk_evolve.schema.conflict_resolution import SimpleEntity, EntityUpdate
from altk_evolve.schema.core import RecordedEntity
from altk_evolve.schema.exceptions import EvolveException
from altk_evolve.utils import call_log
from altk_evolve.utils.utils import clean_llm_response, serialize_content
from altk_evolve.telemetry import model_completion as completion
from litellm import get_supported_openai_params
from pathlib import Path

logger = logging.getLogger(__name__)

# Metadata keys that record how the STORED entity was originally created and so
# must survive an UPDATE unchanged, even when the incoming entity carries a
# different value. Per-write stamps (trace_id, last_accessed) are deliberately
# NOT listed: those should refresh to the incoming write's normalized values.
_STICKY_STORED_METADATA_KEYS = ("generation_method",)

_GROQ_GPT_OSS_CONFLICT_MAX_TOKENS = 8192


def _is_groq_gpt_oss_target(settings: LLMSettings | None = None) -> bool:
    """Is the conflict model GPT-OSS served by Groq, reached by any route?

    Provider and model prefix are not enough. wxo-agentic-memory sets
    EVOLVE_CUSTOM_LLM_PROVIDER=openai whenever it routes through its AI gateway,
    so a Groq-backed model arrives looking like OpenAI and the budget below
    silently stops applying -- on the one model whose reasoning tokens eat the
    reply. Measured against Groq gpt-oss-120b: ~2400 characters of reasoning
    without the cap, ~350 with it.
    """
    settings = settings or llm_settings
    model = settings.conflict_resolution_model.strip().lower()
    if "gpt-oss" not in model:
        return False
    provider = (settings.custom_llm_provider or "").strip().lower()
    if provider == "groq" or model.startswith("groq/"):
        return True
    base_url = (os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE") or "").lower()
    return "groq" in base_url


def _conflict_resolution_completion_options(settings: LLMSettings | None = None) -> dict[str, object]:
    """Per-provider completion options for conflict resolution.

    Ask for JSON mode wherever the provider handles it, so the reply is
    constrained at the source rather than repaired afterwards. Plain
    {"type": "json_object"} rather than a schema: the prompt already fixes the
    shape, and json_object needs no tool routing -- which is what #264 found
    Groq failing on. Verified live against Groq gpt-oss-120b through both the
    groq provider and an OpenAI-compatible base URL.

    GPT-OSS on Groq additionally needs its reasoning bounded, or it spends the
    completion budget before emitting any JSON.
    """
    settings = settings or llm_settings
    supported_params = (
        get_supported_openai_params(
            model=settings.conflict_resolution_model,
            custom_llm_provider=settings.custom_llm_provider,
        )
        or []
    )
    options: dict[str, object] = {}

    if _is_groq_gpt_oss_target(settings):
        options["max_tokens"] = _GROQ_GPT_OSS_CONFLICT_MAX_TOKENS
        # litellm RAISES UnsupportedParamsError rather than dropping this when the
        # provider is openai, even though the Groq endpoint behind it accepts it,
        # so it has to be gated on what litellm thinks it can send.
        if "reasoning_effort" in supported_params:
            options["reasoning_effort"] = "low"
    elif settings.conflict_resolution_max_tokens > 0:
        # The reply holds a decision for every compared entity, so it grows with the
        # memory. Left to the provider default it gets cut off and the write is lost.
        options["max_tokens"] = settings.conflict_resolution_max_tokens

    if "response_format" in supported_params:
        options["response_format"] = {"type": "json_object"}
    return options


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict:
    """Reject redaction collisions instead of silently dropping earlier values."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Redacted JSON contains duplicate object keys")
        result[key] = value
    return result


def _apply_llm_pre_call(content: str | list | dict, model: str) -> str | list | dict:
    """Pass memory content as text to the hook and use only its returned text.

    Serialize the whole content so dictionary keys and numbers are checked too.
    IDs, types, metadata and built-in instructions are never passed here.
    """
    if not hooks_active(HookType.LLM_PRE_CALL):
        return content
    messages = dispatch_llm_pre_call([{"role": "user", "content": serialize_content(content)}], purpose="conflict_resolution", model=model)
    if len(messages) != 1 or not isinstance(messages[0], dict) or messages[0].get("role") != "user":
        raise ValueError("llm_pre_call must return one user message containing text")
    text = messages[0].get("content")
    if not isinstance(text, str):
        raise ValueError("llm_pre_call must return one user message containing text")
    if isinstance(content, (dict, list)):
        try:
            parsed = json.loads(text, object_pairs_hook=_unique_json_object)
        except ValueError:
            pass
        else:
            if isinstance(parsed, (dict, list)):
                return parsed
    return text


@traced("evolve.memory.resolve_conflicts")
def resolve_conflicts(
    old_entities: list[RecordedEntity],
    new_entities: list[RecordedEntity],
    custom_update_entities_prompt: str | None = None,
    *,
    settings: LLMSettings | None = None,
) -> list[EntityUpdate]:
    settings = settings or llm_settings
    simplified_old_entities = SimpleEntity.from_recorded_entities(old_entities)
    simplified_new_entities = SimpleEntity.from_recorded_entities(new_entities)
    new_entities_by_id = {entity.id: entity for entity in new_entities}
    # UPDATE verdicts carry the OLD stored id (kept unchanged, per the prompt),
    # not the temp id new_entities_by_id is keyed by, so map incoming entities
    # by serialized content to trace an UPDATE back to the source. Also index
    # the stored entities (already fetched via the internal read seam) by id so
    # we can preserve their existing metadata as a fallback / merge base.
    new_entities_by_content = {serialize_content(entity.content): entity for entity in new_entities}
    old_entities_by_id = {entity.id: entity for entity in old_entities}

    # Give hooks only the text they may change. Add IDs, types and built-in
    # instructions afterward so a hook cannot replace them in its response.
    for entity in simplified_old_entities + simplified_new_entities:
        entity.content = _apply_llm_pre_call(entity.content, settings.conflict_resolution_model)
        if entity.context is not None:
            # Trigger and task text are memory text too, so they pass the same egress hook.
            redacted = _apply_llm_pre_call(entity.context, settings.conflict_resolution_model)
            entity.context = redacted if isinstance(redacted, dict) else {"context": redacted}
    if custom_update_entities_prompt is not None:
        custom_update_entities_prompt = str(_apply_llm_pre_call(custom_update_entities_prompt, settings.conflict_resolution_model))
    prompt = get_update_entities_messages(simplified_old_entities, simplified_new_entities, custom_update_entities_prompt)
    llm_messages = [{"role": "user", "content": prompt}]

    llm_messages[-1]["content"] += (
        "\nFor each decision include incoming_ids: the IDs of incoming entities that support it. "
        "For UPDATE, DELETE, and a NONE that reaffirms an old memory, identify the contributing incoming IDs explicitly. "
        "Use an empty list for unrelated old memories. Set supersedes=true only when a correction replaces old evidence; "
        "leave it false for additional supporting evidence. Do not invent IDs.\n"
        "Keep the reply short: for NONE, omit content (the stored text is kept unchanged); "
        "never include old_entity. Give content only for ADD and UPDATE."
    )

    # The hook sees only entity text, so the full conflict prompt is logged here, where it is complete.
    call_log.log_prompt("conflict_resolution", settings.conflict_resolution_model, llm_messages)

    last_error: Exception | None = None
    for attempt in range(3):
        try:
            completion_response = completion(
                model=settings.conflict_resolution_model,
                messages=llm_messages,
                custom_llm_provider=settings.custom_llm_provider,
                **_conflict_resolution_completion_options(settings),
            )
            choice = completion_response.choices[0]
            # A budget-capped reply is a different failure from a malformed one and
            # needs a different fix (raise the budget or send fewer entities), so
            # name it rather than surfacing a generic JSON error. Checked only when
            # the content does not parse: a reply can stop exactly at the limit and
            # still be complete, and rejecting that would throw away good output.
            truncated = str(getattr(choice, "finish_reason", "") or "") == "length"
            call_log.log_response(choice.message.content)
            response = clean_llm_response(choice.message.content or "")  # type: ignore[union-attr]
            if not response:
                raise ValueError(
                    "Conflict resolution LLM returned an empty response"
                    + (" because the completion budget was spent before any JSON (finish_reason=length)" if truncated else "")
                )
            try:
                parsed = json.loads(response)
            except json.JSONDecodeError as decode_error:
                if truncated:
                    raise ValueError(
                        "Conflict resolution response was cut off by the completion"
                        " budget (finish_reason=length); raise max_tokens or send"
                        " fewer entities per request"
                    ) from decode_error
                raise
            entity_updates = [
                EntityUpdate.model_validate(_with_none_content(event, new_entities_by_id, old_entities_by_id))
                for event in parsed["entities"]
            ]
            for update in entity_updates:
                if any(identifier not in new_entities_by_id for identifier in update.incoming_ids):
                    raise ValueError("Conflict decision references an unknown incoming ID")
                incoming_target = update.event == "ADD" or (update.event == "NONE" and update.id in new_entities_by_id)
                target = (new_entities_by_id if incoming_target else old_entities_by_id).get(update.id)
                if target is None or update.type != target.type:
                    raise ValueError("Conflict decision references an invalid target ID or type")
                if update.event == "NONE" and incoming_target and set(update.incoming_ids) - {update.id}:
                    raise ValueError("A discarded incoming entity cannot absorb other sources")
                if update.event == "ADD":
                    # Store the incoming entity as generated, not the model's retyped copy:
                    # the model re-emits the text and can paraphrase, truncate or corrupt it
                    # (a "×" came back as "\x19" + "6"). An ADD has no merge to preserve.
                    source_entity = new_entities_by_id[update.id]
                    if serialize_content(update.content) != serialize_content(source_entity.content):
                        logger.info("Conflict resolution ADD %s re-emitted altered content; storing the original.", update.id)
                    update.content = source_entity.content
                    update.metadata = source_entity.metadata
                elif update.event == "UPDATE":
                    # base._update_entity does a WHOLESALE metadata replace, so
                    # leaving update.metadata={} on an UPDATE destroys
                    # plugin-written metadata (normalizer trace_id/created_at,
                    # access-stamp last_accessed). Thread metadata through:
                    # prefer the incoming entity's metadata (which already passed
                    # through memory_pre_write, so it carries the normalized/
                    # stamped values), matched by content, merged OVER the stored
                    # entity's existing metadata so stored-only stamps (e.g.
                    # last_accessed) also survive. If the source incoming entity
                    # can't be identified, fall back to preserving the stored
                    # metadata alone.
                    stored = old_entities_by_id.get(update.id)
                    if stored is not None:
                        logger.info(
                            "Conflict resolution UPDATE %s (incoming %s): %r -> %r",
                            update.id,
                            update.incoming_ids,
                            serialize_content(stored.content)[:500],
                            serialize_content(update.content)[:500],
                        )
                    stored_metadata = (stored.metadata or {}) if stored is not None else {}
                    source = new_entities_by_content.get(serialize_content(update.content))
                    incoming_metadata = (source.metadata or {}) if source is not None else {}
                    merged = {**stored_metadata, **incoming_metadata}
                    # Sticky ADD-time provenance (#289): generation_method records HOW the
                    # stored entity was originally produced, so unlike per-write stamps
                    # (trace_id) it must not be overwritten by the incoming entity.
                    for sticky_key in _STICKY_STORED_METADATA_KEYS:
                        if sticky_key in stored_metadata:
                            merged[sticky_key] = stored_metadata[sticky_key]
                    update.metadata = merged

            return entity_updates
        except Exception as e:
            last_error = e
            logger.warning("Conflict resolution attempt %d/3 failed: %s", attempt + 1, _error_summary(e))
            if attempt < 2:
                # Do not echo invalid model output or exception text. The
                # original scoped inputs remain the only authority for IDs.
                llm_messages = [
                    *llm_messages,
                    {
                        "role": "user",
                        "content": "The previous response failed validation. Return valid JSON using only the actual input IDs "
                        "and their original types, never IDs from the examples. ADD must target an incoming ID; "
                        "UPDATE and DELETE must target an existing ID; NONE may target either. "
                        "incoming_ids may contain only incoming IDs. Return the corrected complete decision list.",
                    },
                ]
                continue
    # Name the cause in the message: callers that record only str(exception) otherwise
    # cannot tell a cut-off reply (raise the budget) from a malformed one.
    raise EvolveException(f"Failed to resolve conflicts after 3 attempts (last error: {_error_summary(last_error)})") from last_error


def _with_none_content(event: object, new_entities_by_id: dict, old_entities_by_id: dict) -> object:
    """Fill the content a NONE decision may omit from the entity it targets.

    The prompt asks for NONE without content, since restating every unchanged memory is
    what made replies outgrow the output budget. A NONE never changes content (the stored
    text is kept), so the target's own content is the correct value. An unknown target is
    left as is and fails validation as before.
    """
    if not isinstance(event, dict) or event.get("event") != "NONE" or "content" in event:
        return event
    target = new_entities_by_id.get(event.get("id")) or old_entities_by_id.get(event.get("id"))
    return {**event, "content": target.content} if target is not None else event


def _error_summary(error: Exception | None) -> str:
    """The error class, plus its message only where the message is ours or positional.

    Pydantic validation messages echo input values (memory text), so only their class
    and error count are given; JSON decode errors carry only a position.
    """
    if error is None:
        return "unknown"
    from pydantic import ValidationError

    if isinstance(error, ValidationError):
        return f"ValidationError ({error.error_count()} errors)"
    if isinstance(error, (ValueError, KeyError, TypeError)):
        return f"{type(error).__name__}: {str(error)[:300]}"
    return type(error).__name__


def get_update_entities_messages(
    old_entities: list["SimpleEntity"],
    new_entities: list["SimpleEntity"],
    custom_update_entities_prompt: str | None = None,
) -> str:
    if custom_update_entities_prompt is None:
        # Guidelines get few-shot examples about guidelines; the default examples are personal
        # facts ("likes cricket"), which teach the wrong notion of "same" for task lessons.
        all_guidelines = bool(old_entities or new_entities) and all(e.type == "guideline" for e in [*old_entities, *new_entities])
        name = "guideline_conflict_resolution.jinja2" if all_guidelines else "default_conflict_resolution.jinja2"
        custom_update_entities_prompt = Template((Path(__file__).parent / "prompts" / name).read_text()).render()

    prompt_input = {
        "custom_update_entities_prompt": custom_update_entities_prompt,
        "old_entities": json.dumps([entity.model_dump(mode="json", exclude_none=True) for entity in old_entities], indent=4),
        "new_entities": json.dumps([entity.model_dump(mode="json", exclude_none=True) for entity in new_entities], indent=4),
    }
    prompt_file = Path(__file__).parent / "prompts/conflict_resolution.jinja2"

    return Template(prompt_file.read_text()).render(**prompt_input)
