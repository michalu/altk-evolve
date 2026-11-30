"""Unit tests for dosage-aware guideline selection (core + top-k retrieval)."""

from datetime import datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from altk_evolve.llm.guidelines.retrieval import GuidelineSelection, format_selection, select_guidelines
from altk_evolve.schema.core import RecordedEntity


def _make_entity(
    entity_id: str,
    content: str,
    task_description: str = "",
    support: int = 1,
    evidence: str | None = None,
    source_tasks: list[str] | None = None,
) -> RecordedEntity:
    metadata: dict = {"support": support}
    if task_description:
        metadata["task_description"] = task_description
    if evidence is not None:
        metadata["evidence"] = evidence
    if source_tasks is not None:
        metadata["sources"] = [{"conversation_id": None, "task_id": task, "status": "supporting"} for task in source_tasks]
    return RecordedEntity(
        id=entity_id,
        content=content,
        type="guideline",
        metadata=metadata,
        created_at=datetime(2025, 1, 1),
    )


def _vec(text: str) -> list[float]:
    """Deterministic orthogonal-ish embedding keyed on a marker word in the text."""
    t = text.lower()
    if "spotify" in t:
        return [1.0, 0.0, 0.0]
    if "venmo" in t:
        return [0.0, 1.0, 0.0]
    if "email" in t:
        return [0.0, 0.0, 1.0]
    return [0.5, 0.5, 0.0]


def _mock_encode(texts, normalize_embeddings=True):
    return np.array([_vec(t) for t in texts])


@pytest.mark.unit
@patch("altk_evolve.llm.guidelines.retrieval._get_sentence_transformer")
class TestSelectGuidelines:
    def _model(self, mock_st):
        model = MagicMock()
        model.encode = _mock_encode
        mock_st.return_value = model
        return model

    def test_threshold_drops_candidates_below_it(self, mock_st):
        self._model(mock_st)
        # Task is about spotify: the spotify source task scores 1.0, the venmo one 0.0 (orthogonal).
        match = _make_entity("m", "Spotify search tip", task_description="spotify task")
        other = _make_entity("o", "Venmo rule", task_description="venmo task")

        sel = select_guidelines([match, other], "do something on spotify", top_k=5, threshold=0.7, embedding_model="test")

        assert [e.id for e in sel.retrieved] == ["m"]

    def test_threshold_can_leave_nothing_retrieved(self, mock_st):
        self._model(mock_st)
        other = _make_entity("o", "Venmo rule", task_description="venmo task")

        sel = select_guidelines([other], "do something on spotify", top_k=5, threshold=0.7, embedding_model="test")

        assert sel.all == []

    def test_threshold_never_drops_the_core(self, mock_st):
        self._model(mock_st)
        core = _make_entity("c", "Handle email pagination", task_description="email task", support=3)

        sel = select_guidelines([core], "do something on spotify", top_k=5, core_support=3, threshold=0.7, embedding_model="test")

        assert [e.id for e in sel.core] == ["c"]

    def test_default_threshold_keeps_every_candidate(self, mock_st):
        self._model(mock_st)
        other = _make_entity("o", "Venmo rule", task_description="venmo task")

        sel = select_guidelines([other], "do something on spotify", top_k=5, embedding_model="test")

        assert [e.id for e in sel.retrieved] == ["o"]

    def test_core_always_included_regardless_of_similarity(self, mock_st):
        self._model(mock_st)
        # Core (support 3) is about email; task is about spotify -> dissimilar, still included.
        core = _make_entity("c", "Handle email pagination", task_description="email task", support=3)
        cand = _make_entity("s", "Spotify search tip", task_description="spotify task", support=1)

        sel = select_guidelines([core, cand], "do something on spotify", top_k=5, core_support=3, embedding_model="test")

        assert [e.id for e in sel.core] == ["c"]
        assert [e.id for e in sel.retrieved] == ["s"]

    def test_rewordings_from_one_task_do_not_make_a_guideline_core(self, mock_st):
        # Ten rewordings merged from a single source task: support 10, but one distinct source.
        self._model(mock_st)
        reworded = _make_entity("r", "Venmo rule", task_description="a venmo task", support=10, source_tasks=["t1"] * 10)
        sel = select_guidelines([reworded], "pay on venmo", top_k=5, core_support=3, embedding_model="test")
        assert [e.id for e in sel.core] == []
        assert [e.id for e in sel.retrieved] == ["r"]

    def test_core_counts_distinct_source_tasks(self, mock_st):
        self._model(mock_st)
        recurring = _make_entity("c", "Handle email pagination", task_description="email task", support=3, source_tasks=["t1", "t2", "t3"])
        sel = select_guidelines([recurring], "do something on spotify", top_k=5, core_support=3, embedding_model="test")
        assert [e.id for e in sel.core] == ["c"]

    def test_superseded_sources_do_not_count(self, mock_st):
        self._model(mock_st)
        entity = _make_entity("c", "Email rule", task_description="email task", support=3, source_tasks=["t1", "t2", "t3"])
        entity.metadata["sources"][2]["status"] = "superseded"
        sel = select_guidelines([entity], "spotify", top_k=5, core_support=3, embedding_model="test")
        assert [e.id for e in sel.core] == []

    def test_min_support_counts_distinct_source_tasks(self, mock_st):
        self._model(mock_st)
        reworded = _make_entity("r", "Venmo rule", task_description="a venmo task", support=4, source_tasks=["t1", "t1"])
        sel = select_guidelines([reworded], "pay on venmo", top_k=5, core_support=3, min_support=2, embedding_model="test")
        assert sel.all == []

    def test_a_guideline_without_recorded_sources_keeps_its_support(self, mock_st):
        # Legacy entities predate source provenance; their stored support still applies.
        self._model(mock_st)
        legacy = _make_entity("c", "Email rule", task_description="email task", support=3)
        sel = select_guidelines([legacy], "spotify", top_k=5, core_support=3, embedding_model="test")
        assert [e.id for e in sel.core] == ["c"]

    @pytest.mark.parametrize(
        "partial",
        [
            pytest.param(lambda md: md.update(provenance_incomplete=True), id="provenance_incomplete"),
            pytest.param(
                lambda md: md["sources"].append({"conversation_id": "c9", "task_id": None, "status": "supporting"}), id="conversation-only"
            ),
        ],
    )
    def test_partial_provenance_keeps_the_stored_support(self, mock_st, partial):
        # A merge that took in a guideline with no known source sums its support, but only
        # some of it shows up as task ids; counting just those would drop it from the core.
        self._model(mock_st)
        merged = _make_entity("m", "Email rule", task_description="email task", support=3, source_tasks=["t1"])
        partial(merged.metadata)
        sel = select_guidelines([merged], "spotify", top_k=5, core_support=3, embedding_model="test")
        assert [e.id for e in sel.core] == ["m"]

    def test_partial_provenance_never_counts_below_the_known_tasks(self, mock_st):
        self._model(mock_st)
        merged = _make_entity("m", "Email rule", task_description="email task", support=1, source_tasks=["t1", "t2", "t3"])
        merged.metadata["provenance_incomplete"] = True
        sel = select_guidelines([merged], "spotify", top_k=5, core_support=3, embedding_model="test")
        assert [e.id for e in sel.core] == ["m"]

    @pytest.mark.parametrize("task_id", [["t1"], {"id": "t1"}])
    def test_an_unhashable_task_id_is_ignored(self, mock_st, task_id):
        # Metadata can be written through a patch, REST or MCP; one bad record must not fail
        # selection for the whole namespace.
        self._model(mock_st)
        odd = _make_entity("o", "Email rule", task_description="email task", support=1, source_tasks=["t1"])
        odd.metadata["sources"][0]["task_id"] = task_id
        ok = _make_entity("k", "Venmo rule", task_description="a venmo task", support=3, source_tasks=["t1", "t2", "t3"])
        sel = select_guidelines([odd, ok], "spotify", top_k=5, core_support=3, embedding_model="test")
        assert [e.id for e in sel.core] == ["k"]
        assert [e.id for e in sel.retrieved] == ["o"]

    @pytest.mark.parametrize("support", ["high", [3], {"n": 3}])
    def test_an_unusable_stored_support_counts_as_one(self, mock_st, support):
        self._model(mock_st)
        legacy = _make_entity("c", "Email rule", task_description="email task")
        legacy.metadata["support"] = support
        sel = select_guidelines([legacy], "spotify", top_k=5, core_support=1, min_support=1, embedding_model="test")
        assert [e.id for e in sel.core] == ["c"]

    def test_topk_ranked_by_source_task_similarity(self, mock_st):
        self._model(mock_st)
        cands = [
            _make_entity("spotify", "Spotify rule", task_description="a spotify task", support=1),
            _make_entity("venmo", "Venmo rule", task_description="a venmo task", support=1),
            _make_entity("email", "Email rule", task_description="an email task", support=1),
        ]
        sel = select_guidelines(cands, "pay someone on venmo", top_k=1, core_support=3, embedding_model="test")

        assert sel.core == []
        assert [e.id for e in sel.retrieved] == ["venmo"]

    def test_a_guideline_merged_across_tasks_scores_by_its_best_source_task(self, mock_st):
        self._model(mock_st)
        # Listed first, so it wins a tie: ranked by content alone, the merged guideline ties it.
        generic = _make_entity("generic", "Generic rule", task_description="a generic task", support=1)
        merged = _make_entity("merged", "Check the API docs first", support=2)
        merged.metadata["source_tasks"] = ["a spotify task", "a venmo task"]

        for query in ("make a spotify playlist", "pay someone on venmo"):
            sel = select_guidelines([generic, merged], query, top_k=1, core_support=3, embedding_model="test")
            assert [e.id for e in sel.retrieved] == ["merged"], query

    def test_a_merged_guideline_also_scores_by_a_task_description_set_later(self, mock_st):
        self._model(mock_st)
        # A conflict-resolution update or a metadata patch can set a new task description
        # on a cross-task merge; its earlier source tasks still count, and so does the new one.
        generic = _make_entity("generic", "Generic rule", task_description="a generic task", support=1)
        merged = _make_entity("merged", "Check the API docs first", task_description="an email task", support=2)
        merged.metadata["source_tasks"] = ["a spotify task", "a venmo task"]

        for query in ("make a spotify playlist", "pay someone on venmo", "send an email"):
            sel = select_guidelines([generic, merged], query, top_k=1, core_support=3, embedding_model="test")
            assert [e.id for e in sel.retrieved] == ["merged"], query

    @pytest.mark.parametrize("malformed", [5, "spotify", {"a spotify task": 1}, None])
    def test_a_source_tasks_value_that_is_not_a_list_is_ignored(self, mock_st, malformed):
        self._model(mock_st)
        # Written through a metadata patch, REST or MCP, a non-list must not fail retrieval for
        # the whole namespace, nor be split into characters or keys: the task description ranks it.
        spotify = _make_entity("spotify", "Spotify rule", task_description="a spotify task", support=1)
        venmo = _make_entity("venmo", "Venmo rule", task_description="a venmo task", support=1)
        venmo.metadata["source_tasks"] = malformed

        sel = select_guidelines([spotify, venmo], "pay someone on venmo", top_k=1, core_support=3, embedding_model="test")

        assert [e.id for e in sel.retrieved] == ["venmo"]

    def test_a_guideline_without_a_task_is_ranked_by_its_content(self, mock_st):
        self._model(mock_st)
        # Neither has a task; ranked against an empty string instead, both would tie on the generic vector.
        spotify = _make_entity("spotify", "Search Spotify by exact title", support=1)
        venmo = _make_entity("venmo", "Confirm the Venmo recipient first", support=1)
        venmo.metadata["source_tasks"] = 5

        sel = select_guidelines([spotify, venmo], "pay someone on venmo", top_k=1, core_support=3, embedding_model="test")

        assert [e.id for e in sel.retrieved] == ["venmo"]

    def test_min_support_filters_candidate_pool(self, mock_st):
        self._model(mock_st)
        cands = [
            _make_entity("weak", "Venmo weak", task_description="a venmo task", support=1),
            _make_entity("strong", "Venmo strong", task_description="a venmo task", support=2),
        ]
        sel = select_guidelines(cands, "pay on venmo", top_k=5, core_support=3, min_support=2, embedding_model="test")

        assert [e.id for e in sel.retrieved] == ["strong"]

    def test_near_core_candidate_dropped(self, mock_st):
        self._model(mock_st)
        # Candidate content duplicates the core content -> dropped as already covered.
        core = _make_entity("c", "Venmo rule", task_description="venmo core", support=3)
        dup = _make_entity("d", "Venmo rule", task_description="a venmo task", support=1)
        fresh = _make_entity("f", "Email rule", task_description="an email task", support=1)

        sel = select_guidelines([core, dup, fresh], "venmo payment", top_k=5, core_support=3, near_core_thresh=0.9, embedding_model="test")

        assert [e.id for e in sel.core] == ["c"]
        assert "d" not in {e.id for e in sel.retrieved}
        assert "f" in {e.id for e in sel.retrieved}

    def test_dedup_drops_near_identical_candidate(self, mock_st):
        self._model(mock_st)
        # v1 and v2 have identical content (same embedding) -> dedup keeps one; email is distinct.
        v1 = _make_entity("v1", "Venmo rule", task_description="a venmo task", support=1)
        v2 = _make_entity("v2", "Venmo rule", task_description="another venmo task", support=1)
        email = _make_entity("email", "Email rule", task_description="an email task", support=1)

        sel = select_guidelines([v1, v2, email], "venmo payment", top_k=5, core_support=3, dedup_thresh=0.9, embedding_model="test")

        retrieved_ids = {e.id for e in sel.retrieved}
        assert len(retrieved_ids & {"v1", "v2"}) == 1  # exactly one of the duplicates survives
        assert "email" in retrieved_ids
        assert len(sel.retrieved) == 2

    def test_topk_zero_returns_core_only(self, mock_st):
        self._model(mock_st)
        core = _make_entity("c", "Email rule", task_description="email", support=3)
        cand = _make_entity("s", "Spotify rule", task_description="spotify", support=1)
        sel = select_guidelines([core, cand], "spotify task", top_k=0, core_support=3, embedding_model="test")
        assert [e.id for e in sel.core] == ["c"]
        assert sel.retrieved == []

    def test_no_candidates_returns_core_only(self, mock_st):
        self._model(mock_st)
        core = _make_entity("c", "Email rule", task_description="email", support=3)
        sel = select_guidelines([core], "email task", top_k=5, core_support=3, embedding_model="test")
        assert [e.id for e in sel.core] == ["c"]
        assert sel.retrieved == []


@pytest.mark.unit
def test_format_selection_renders_core_and_retrieved():
    core = [_make_entity("c", "Always paginate", support=3)]
    retrieved = [_make_entity("r", "Use exact match search", support=1)]
    text = format_selection(GuidelineSelection(core=core, retrieved=retrieved))
    assert "Always paginate" in text
    assert "Additional task-specific guidelines" in text
    assert "Use exact match search" in text


@pytest.mark.unit
def test_format_selection_without_core_has_no_empty_section():
    retrieved = [_make_entity("r", "Use exact match search", support=1)]
    text = format_selection(GuidelineSelection(core=[], retrieved=retrieved))
    lines = text.splitlines()
    assert lines[0].startswith("Guidelines retrieved from similar past tasks")
    assert lines[1] == "- Use exact match search"
    assert "Additional task-specific guidelines" not in text
    assert "\n\n\n" not in text


@pytest.mark.unit
def test_format_selection_empty_selection_is_empty_text():
    assert format_selection(GuidelineSelection(core=[], retrieved=[])) == ""


@pytest.mark.unit
class TestClientSelectGuidelines:
    def test_select_guidelines_filters_evidence_and_delegates(self):
        from altk_evolve.frontend.client.evolve_client import EvolveClient

        entities = [
            _make_entity("ok", "keep me", support=1, evidence="failure"),
            _make_entity("drop", "drop me", support=1, evidence="success"),
            _make_entity("unknown", "keep unknown", support=1),
        ]
        mock_backend = MagicMock()
        client = EvolveClient.__new__(EvolveClient)
        client.backend = mock_backend
        client.config = MagicMock()
        client.config.retrieval_top_k = 5
        client.config.core_support = 3
        client.config.min_support = 1
        client.config.evidence_filter = "failure"
        client.config.retrieval_similarity_key = "source_task"
        client.config.retrieval_near_core_thresh = 0.75
        client.config.retrieval_dedup_thresh = 0.90

        captured = {}

        def fake_select(ents, task_query, **kwargs):
            captured["ids"] = [e.id for e in ents]
            return GuidelineSelection(core=list(ents), retrieved=[])

        with (
            patch.object(client, "get_all_entities", return_value=entities),
            patch("altk_evolve.llm.guidelines.retrieval.select_guidelines", side_effect=fake_select),
        ):
            client.select_guidelines("ns", "some task")

        # success-evidence guideline dropped; failure + unknown kept.
        assert captured["ids"] == ["ok", "unknown"]

    def test_select_guidelines_fetches_full_unlimited_pool(self):
        """Guards against a silent cap: the candidate pool must not be limited to the
        get_all_entities default (100), or retrieval would ignore most guidelines."""
        from altk_evolve.frontend.client.evolve_client import EvolveClient

        client = EvolveClient.__new__(EvolveClient)
        client.backend = MagicMock()
        client.config = MagicMock()
        client.config.retrieval_top_k = 5
        client.config.core_support = 3
        client.config.min_support = 1
        client.config.evidence_filter = "all"
        client.config.retrieval_similarity_key = "source_task"
        client.config.retrieval_near_core_thresh = 0.75
        client.config.retrieval_dedup_thresh = 0.90

        with patch.object(client, "get_all_entities", return_value=[]) as mock_get:
            client.select_guidelines("ns", "some task")

        mock_get.assert_called_once_with("ns", filters={"type": "guideline"}, limit=10000)


@pytest.mark.unit
class TestInjectionModeRouting:
    """get_guidelines must honor EvolveConfig.injection_mode (default 'static')."""

    def test_static_mode_uses_full_playbook_path(self):
        import altk_evolve.config.evolve as cfg
        import altk_evolve.frontend.mcp.mcp_server as mcp

        with (
            patch.object(cfg.evolve_config, "injection_mode", "static"),
            patch.object(mcp, "get_entities_logic", return_value="STATIC") as static_path,
            patch.object(mcp, "get_relevant_guidelines", return_value="RETRIEVAL") as retrieval_path,
        ):
            out = mcp.get_guidelines("do a task")

        assert out == "STATIC"
        static_path.assert_called_once()
        retrieval_path.assert_not_called()

    def test_retrieval_mode_routes_through_dosage_path(self):
        import altk_evolve.config.evolve as cfg
        import altk_evolve.frontend.mcp.mcp_server as mcp

        with (
            patch.object(cfg.evolve_config, "injection_mode", "retrieval"),
            patch.object(mcp, "get_entities_logic", return_value="STATIC") as static_path,
            patch.object(mcp, "get_relevant_guidelines", return_value="RETRIEVAL") as retrieval_path,
        ):
            out = mcp.get_guidelines("do a task")

        assert out == "RETRIEVAL"
        retrieval_path.assert_called_once()
        static_path.assert_not_called()


@pytest.mark.unit
class TestAttributedGuidelines:
    def test_static_mode_preserves_entity_ids(self):
        import json

        import altk_evolve.config.evolve as cfg
        import altk_evolve.frontend.mcp.mcp_server as mcp

        entities = [
            _make_entity("g-1", "Keep summaries concise"),
            _make_entity("g-2", "Name the action owner"),
        ]
        client = MagicMock()
        client.search_entities.return_value = entities

        with (
            patch.object(cfg.evolve_config, "injection_mode", "static"),
            patch.object(mcp, "_resolve_namespace", return_value="ns"),
            patch.object(mcp, "get_client", return_value=client),
        ):
            out = json.loads(mcp.get_guidelines_with_attribution("prepare an update"))

        assert out == {
            "text": "# Guidelines for: prepare an update\n\n1. Keep summaries concise\n2. Name the action owner",
            "entity_ids": ["g-1", "g-2"],
            "entity_revisions": {"g-1": None, "g-2": None},
            "namespace_id": "ns",
        }

    def test_retrieval_mode_preserves_core_and_retrieved_ids(self):
        import json

        import altk_evolve.config.evolve as cfg
        import altk_evolve.frontend.mcp.mcp_server as mcp

        core = _make_entity("core", "Always name the owner", support=3)
        retrieved = _make_entity("specific", "Lead with the decision")
        client = MagicMock()
        client.select_guidelines.return_value = GuidelineSelection(
            core=[core],
            retrieved=[retrieved],
        )

        with (
            patch.object(cfg.evolve_config, "injection_mode", "retrieval"),
            patch.object(mcp, "_resolve_namespace", return_value="ns"),
            patch.object(mcp, "get_client", return_value=client),
        ):
            out = json.loads(mcp.get_guidelines_with_attribution("prepare an update"))

        assert out["entity_ids"] == ["core", "specific"]
        assert "Always name the owner" in out["text"]
        assert "Lead with the decision" in out["text"]


@pytest.mark.unit
def test_embed_cache_encodes_each_text_once():
    from altk_evolve.llm.guidelines import retrieval

    model = MagicMock()
    model.encode = MagicMock(side_effect=_mock_encode)
    with patch("altk_evolve.llm.guidelines.retrieval._get_sentence_transformer", return_value=model):
        first = retrieval._embed(["spotify task", "venmo task"], "m")
        second = retrieval._embed(["venmo task", "email task", "spotify task"], "m")

    # The second call encodes only the text it had not seen; order and values follow the request.
    assert [call.args[0] for call in model.encode.call_args_list] == [["spotify task", "venmo task"], ["email task"]]
    np.testing.assert_array_equal(second[0], first[1])
    np.testing.assert_array_equal(second[2], first[0])
    np.testing.assert_array_equal(second[1], [0.0, 0.0, 1.0])


@pytest.mark.unit
class TestPerformerGate:
    PATTERNS = [r"\bhow (do|can|should|would|could) (i|we)\b"]

    def _g(self, entity_id: str, performed_by: str | None) -> RecordedEntity:
        entity = _make_entity(entity_id, f"rule {entity_id}")
        if performed_by is not None:
            entity.metadata["performed_by"] = performed_by
        return entity

    def test_conversation_performer(self):
        from altk_evolve.llm.guidelines.retrieval import conversation_performer

        assert conversation_performer("How do I check the current value, then change it?", self.PATTERNS) == "user"
        assert conversation_performer("Check the current value and walk me through the change.", self.PATTERNS) == "agent"
        assert conversation_performer("Guide me through the change and its implications.", self.PATTERNS) == "agent"

    def test_filter_keeps_matching_any_and_unlabelled(self):
        from altk_evolve.llm.guidelines.retrieval import filter_by_performer

        pool = [self._g("u", "user"), self._g("a", "agent"), self._g("x", "any"), self._g("n", None), self._g("z", "bogus")]

        agent = filter_by_performer(pool, "Guide me through the change.", self.PATTERNS)
        user = filter_by_performer(pool, "How do I check it?", self.PATTERNS)

        assert [e.id for e in agent] == ["a", "x", "n", "z"]
        assert [e.id for e in user] == ["u", "x", "n", "z"]

    def test_default_patterns_classify_how_do_i(self):
        from altk_evolve.config.evolve import EvolveConfig
        from altk_evolve.llm.guidelines.retrieval import conversation_performer

        patterns = EvolveConfig().retrieval_user_runs_patterns
        assert conversation_performer("How do I check the setting and enable it?", patterns) == "user"
        assert conversation_performer("What should I run to verify it?", patterns) == "user"
        assert conversation_performer("Check the setting yourself and enable it.", patterns) == "agent"
        assert conversation_performer("First check for active connections, then walk me through it.", patterns) == "agent"


def _client(tmp_path, **config):
    from altk_evolve.config.evolve import EvolveConfig
    from altk_evolve.config.filesystem import FilesystemSettings
    from altk_evolve.frontend.client.evolve_client import EvolveClient

    return EvolveClient(config=EvolveConfig(backend="filesystem", settings=FilesystemSettings(data_dir=str(tmp_path)), **config))


def _labelled(entity_id: str, label: str | None, task: str = "") -> RecordedEntity:
    entity = _make_entity(entity_id, f"rule {entity_id}", task_description=task)
    if label is not None:
        entity.metadata["performed_by"] = label
class TestAttributionDetails:
    """get_guidelines_with_attribution(include_details=True) adds each guideline's record; without it, nothing changes."""

    @staticmethod
    def _entities():
        merged = _make_entity("merged", "Always name the owner", support=3, source_tasks=["t1", "t2", "t1"])
        merged.metadata["sources"].append({"conversation_id": "c", "task_id": "t3", "status": "superseded"})
        merged.metadata.update({"memory_revision": 2, "trigger": "When writing an update"})
        legacy = _make_entity("legacy", "Lead with the decision")
        legacy.metadata["source_task_id"] = "cortex:abc:1-4"
        unknown = _make_entity("unknown", {"rule": "Keep it short"})
        return merged, legacy, unknown

    def _call(self, mode, **kwargs):
        import altk_evolve.config.evolve as cfg
        import altk_evolve.frontend.mcp.mcp_server as mcp

        merged, legacy, unknown = self._entities()
        client = MagicMock()
        client.select_guidelines.return_value = GuidelineSelection(core=[merged], retrieved=[legacy, unknown])
        client.search_entities.return_value = [merged, legacy, unknown]
        with (
            patch.object(cfg.evolve_config, "injection_mode", mode),
            patch.object(mcp, "_resolve_namespace", return_value="ns"),
            patch.object(mcp, "get_client", return_value=client),
        ):
            return mcp.get_guidelines_with_attribution("prepare an update", **kwargs)

    # What base 7730b4d1 (before include_details existed) returned for these entities, captured
    # through fastmcp.Client.call_tool. A response without the flag must stay these exact bytes.
    GOLDEN = {
        "retrieval": '{"text": "Guidelines learned from past task attempts (follow these carefully; they address the most common mistakes):\\n\\n- Always name the owner\\n\\nAdditional task-specific guidelines retrieved from similar past tasks:\\n- Lead with the decision\\n- {\'rule\': \'Keep it short\'}", "entity_ids": ["merged", "legacy", "unknown"], "entity_revisions": {"merged": 2, "legacy": null, "unknown": null}, "namespace_id": "ns"}',
        "static": '{"text": "# Guidelines for: prepare an update\\n\\n1. Always name the owner\\n2. Lead with the decision\\n3. {\'rule\': \'Keep it short\'}", "entity_ids": ["merged", "legacy", "unknown"], "entity_revisions": {"merged": 2, "legacy": null, "unknown": null}, "namespace_id": "ns"}',
    }

    def _call_mcp(self, mode, arguments):
        """The tool through the MCP layer, as a client calls it, so argument validation applies."""
        import asyncio

        import altk_evolve.config.evolve as cfg
        import altk_evolve.frontend.mcp.mcp_server as mcp
        from fastmcp import Client

        merged, legacy, unknown = self._entities()
        client = MagicMock()
        client.select_guidelines.return_value = GuidelineSelection(core=[merged], retrieved=[legacy, unknown])
        client.search_entities.return_value = [merged, legacy, unknown]

        async def call():
            async with Client(mcp.mcp) as session:
                result = await session.call_tool("get_guidelines_with_attribution", arguments)
            return result.content[0].text

        with (
            patch.object(cfg.evolve_config, "injection_mode", mode),
            patch.object(mcp, "_resolve_namespace", return_value="ns"),
            patch.object(mcp, "get_client", return_value=client),
        ):
            return asyncio.run(call())

    @pytest.mark.parametrize("mode", ["retrieval", "static"])
    def test_without_the_flag_the_response_is_byte_for_byte_unchanged(self, mode):
        assert self._call_mcp(mode, {"task": "prepare an update"}) == self.GOLDEN[mode]
        assert self._call_mcp(mode, {"task": "prepare an update", "include_details": False}) == self.GOLDEN[mode]

    @pytest.mark.parametrize("mode", ["retrieval", "static"])
    def test_the_flag_adds_each_guidelines_content_trigger_and_sources(self, mode):
        import json

        out = json.loads(self._call(mode, include_details=True))

        assert out["guidelines"] == [
            {
                "id": "merged",
                "content": "Always name the owner",
                "trigger": "When writing an update",
                # Distinct, supporting only: t1 once, the superseded t3 left out.
                "source_task_ids": ["t1", "t2"],
            },
            # Stored before sources existed: its source_task_id.
            {"id": "legacy", "content": "Lead with the decision", "trigger": None, "source_task_ids": ["cortex:abc:1-4"]},
            # Structured content is returned as stored.
            {"id": "unknown", "content": {"rule": "Keep it short"}, "trigger": None, "source_task_ids": []},
        ]
        assert [g["id"] for g in out["guidelines"]] == out["entity_ids"]
        assert list(out) == ["text", "entity_ids", "entity_revisions", "namespace_id", "guidelines"]

    def test_the_flag_leaves_out_internal_metadata(self):
        import json

        out = json.loads(self._call("retrieval", include_details=True))

        assert all(set(g) == {"id", "content", "trigger", "source_task_ids"} for g in out["guidelines"])

    def test_the_tool_schema_keeps_the_flag_optional(self):
        import asyncio

        import altk_evolve.frontend.mcp.mcp_server as mcp

        tool = asyncio.run(mcp.mcp.get_tool("get_guidelines_with_attribution"))

        assert tool.parameters["required"] == ["task"]
        assert tool.parameters["properties"]["include_details"]["default"] is False
        # A plain boolean: an optional (bool | None) flag would become anyOf[boolean, null].
        assert tool.parameters["properties"]["include_details"]["type"] == "boolean"


def _sourced(*task_ids, **metadata):
    entity = _make_entity("g", "content")
    entity.metadata.pop("support")  # so _support falls back to 1, the default, when no task counts
    if task_ids:
        entity.metadata["sources"] = [{"conversation_id": "c", "task_id": task, "status": "supporting"} for task in task_ids]
    entity.metadata.update(metadata)
    return entity


@pytest.mark.unit
class TestPerformerGateWiring:
    def test_gate_drops_other_performer_before_retrieval(self, tmp_path):
        client = _client(tmp_path, retrieval_performer_gate=True)
        client.get_all_entities = MagicMock(return_value=[_labelled("u", "user"), _labelled("a", "agent"), _labelled("x", "any")])
        with patch("altk_evolve.llm.guidelines.retrieval.select_guidelines", return_value=GuidelineSelection()) as sel:
            client.select_guidelines("ns", "Guide me through the change.")

        assert [e.id for e in sel.call_args.args[0]] == ["a", "x"]
        assert sel.call_args.kwargs["threshold_for"] is None

    def test_gate_off_passes_everything(self, tmp_path):
        client = _client(tmp_path)
        client.get_all_entities = MagicMock(return_value=[_labelled("u", "user"), _labelled("a", "agent")])
        with patch("altk_evolve.llm.guidelines.retrieval.select_guidelines", return_value=GuidelineSelection()) as sel:
            client.select_guidelines("ns", "Guide me through the change.")

        assert [e.id for e in sel.call_args.args[0]] == ["u", "a"]

    def test_user_label_threshold_only_in_user_conversations(self, tmp_path):
        client = _client(tmp_path, retrieval_performer_gate=True, retrieval_threshold=0.75, retrieval_user_label_threshold=0.5)
        client.get_all_entities = MagicMock(return_value=[_labelled("u", "user"), _labelled("x", "any")])
        with patch("altk_evolve.llm.guidelines.retrieval.select_guidelines", return_value=GuidelineSelection()) as sel:
            client.select_guidelines("ns", "How do I check it?")
            threshold_for = sel.call_args.kwargs["threshold_for"]
            client.select_guidelines("ns", "Check it yourself.")

        assert threshold_for(_labelled("u", "user")) == 0.5
        assert threshold_for(_labelled("x", "any")) == 0.75
        assert sel.call_args.kwargs["threshold_for"] is None


@pytest.mark.unit
@patch("altk_evolve.llm.guidelines.retrieval._get_sentence_transformer")
class TestPerCandidateThreshold:
    def test_lower_threshold_admits_a_weaker_match(self, mock_st):
        model = MagicMock()
        model.encode = _mock_encode
        mock_st.return_value = model
        # "spotify" query: the venmo-task guideline scores 0.0, the mixed one ~0.71.
        strong = _make_entity("s", "Spotify tip", task_description="spotify task")
        mixed = _make_entity("m", "Mixed tip", task_description="some task")
        plain = select_guidelines([strong, mixed], "spotify", top_k=5, threshold=0.75, embedding_model="test")
        relaxed = select_guidelines(
            [strong, mixed],
            "spotify",
            top_k=5,
            threshold=0.75,
            threshold_for=lambda e: 0.5 if e.id == "m" else 0.75,
            embedding_model="test",
        )

        assert [e.id for e in plain.retrieved] == ["s"]
        assert [e.id for e in relaxed.retrieved] == ["s", "m"]
@pytest.mark.parametrize(
    ("entity", "listed", "support"),
    [
        (_sourced("t1", "t2", "t1"), ["t1", "t2"], 2),
        (_sourced(7), ["7"], 1),
        # Compared as stored, as the support count compares them: two tasks.
        (_sourced(1, "1"), ["1", "1"], 2),
        # Falsy and non-scalar IDs name no task: none listed, and the count falls back.
        (_sourced(0), [], 1),
        (_sourced(""), [], 1),
        (_sourced(None), [], 1),
        (_sourced(["t1"]), [], 1),
        (_sourced("  "), ["  "], 1),
        # Legacy metadata reaches both through provenance.sources().
        (_sourced(source_task_id="cortex:abc:1-4"), ["cortex:abc:1-4"], 1),
        (_sourced(source_task_id=0), [], 1),
    ],
    ids=["distinct", "int", "int-and-str", "zero", "empty", "none", "list", "blank", "legacy", "legacy-zero"],
)
def test_source_task_ids_lists_the_tasks_the_support_count_counts(entity, listed, support):
    from altk_evolve.llm.guidelines.retrieval import _support
    from altk_evolve.schema.provenance import source_task_ids

    assert source_task_ids(entity) == listed
    assert _support(entity) == support
    if listed:  # complete provenance: the support count is the number of listed tasks
        assert _support(entity) == len(listed)
