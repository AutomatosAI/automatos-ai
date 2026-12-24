"""Unit tests for MemorySection."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from modules.context.sections.base import SectionContext
from modules.context.sections.memory import MemorySection


@pytest.fixture(autouse=True)
def _the_store_can_embed(monkeypatch):
    """These tests are about recall, so the store has an embedding provider. With none, the
    section adds the Memory Is Off block (tests/test_memory_off_is_said_not_empty.py)."""
    monkeypatch.setattr("modules.context.sections.memory.store_cannot_embed", AsyncMock(return_value=False))


@pytest.fixture
def memory():
    return MemorySection()


def _ctx(messages=None, skip_memory=False, **kwargs):
    """Build a minimal SectionContext for memory tests."""
    kw = dict(kwargs)
    if skip_memory:
        kw["skip_memory"] = True
    return SectionContext(
        agent=SimpleNamespace(id=42, name="MemAgent"),
        workspace_id="ws_mem_test",
        messages=messages or [{"role": "user", "content": "What do you remember?"}],
        kwargs=kw,
    )


class TestMemorySectionRender:
    """Tests for successful memory rendering."""

    @pytest.mark.asyncio
    async def test_skip_memory_returns_empty(self, memory):
        ctx = _ctx(skip_memory=True)
        result = await memory.render(ctx)
        assert result == ""

    @pytest.mark.asyncio
    @patch("modules.context.sections.memory.MemorySection._try_context_router")
    @patch("modules.context.sections.memory.MemorySection._build_from_smart_memory")
    async def test_falls_back_to_smart_memory_when_context_router_returns_none(
        self, mock_smart, mock_router, memory
    ):
        mock_router.return_value = None
        mock_smart.return_value = "## What You Know About This User\n\n- Likes coffee"

        ctx = _ctx()
        result = await memory.render(ctx)

        assert "Likes coffee" in result
        mock_smart.assert_called_once()

    @pytest.mark.asyncio
    @patch("modules.context.sections.memory.MemorySection._try_context_router")
    async def test_uses_context_router_when_available(self, mock_router, memory):
        bundle = SimpleNamespace(
            long_term_memories=[{"memory": "User prefers dark mode"}],
            session_summary=None,
            daily_logs=None,
            temporal_results=None,
            knowledge_awareness=None,
        )
        mock_router.return_value = bundle

        ctx = _ctx()
        result = await memory.render(ctx)

        assert "dark mode" in result

    @pytest.mark.asyncio
    async def test_stashes_memory_context_in_kwargs(self, memory):
        """Rendered memory text should be stored in ctx.kwargs['_memory_context']."""
        bundle = SimpleNamespace(
            long_term_memories=[{"memory": "remembers this"}],
            session_summary=None,
            daily_logs=None,
            temporal_results=None,
            knowledge_awareness=None,
        )
        with patch.object(memory, "_try_context_router", return_value=bundle):
            ctx = _ctx()
            await memory.render(ctx)

        assert "_memory_context" in ctx.kwargs
        assert "remembers this" in ctx.kwargs["_memory_context"]


class TestMemorySectionFailureResilience:
    """Memory retrieval failures must NEVER crash the prompt build."""

    @pytest.mark.asyncio
    async def test_render_catches_all_exceptions(self, memory):
        """If _build() raises, render() returns empty string."""
        with patch.object(
            memory, "_build", side_effect=RuntimeError("total failure")
        ):
            ctx = _ctx()
            result = await memory.render(ctx)

        assert result == ""

    @pytest.mark.asyncio
    @patch("modules.context.sections.memory.MemorySection._try_context_router")
    @patch("modules.context.sections.memory.MemorySection._build_from_smart_memory")
    async def test_smart_memory_failure_returns_empty(
        self, mock_smart, mock_router, memory
    ):
        mock_router.return_value = None
        mock_smart.side_effect = Exception("smart memory exploded")

        ctx = _ctx()
        # _build will raise, render catches it
        result = await memory.render(ctx)
        assert result == ""

    @pytest.mark.asyncio
    async def test_no_messages_no_task_returns_empty(self, memory):
        """With no user messages and no task_description, query is empty -> no memories."""
        with (
            patch.object(memory, "_try_context_router", return_value=None),
            patch.object(memory, "_build_from_smart_memory", return_value=""),
        ):
            ctx = _ctx(messages=[])
            result = await memory.render(ctx)
            assert result == ""


class TestMemorySectionAttributes:
    """Tests for section metadata."""

    def test_name(self, memory):
        assert memory.name == "memory"

    def test_priority(self, memory):
        assert memory.priority == 6

    def test_max_tokens(self, memory):
        """The setting bounds what is remembered; the platform's words around it come on top."""
        assert memory.remembered_max_tokens == 1500
        assert memory.max_tokens > 1500
        assert memory.max_tokens < 1500 + 600

    def test_no_cap_stays_no_cap(self, monkeypatch):
        monkeypatch.setattr("config.config.MEMORY_SECTION_MAX_TOKENS", 0)
        assert MemorySection().max_tokens == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("memory_off", [False, True])
    async def test_a_full_block_keeps_its_last_line(self, memory, monkeypatch, memory_off):
        """The rule and the memory-off note are put around the recalled text after it is cut to its
        cap. The budget then cut the whole block to that same cap, from its end."""
        from core.context_guard import count_tokens, truncate_to_token_budget
        from modules.context.budget import RenderedSection, TokenBudget, TokenBudgetManager
        from modules.context.remembered_figures import REMEMBERED_RULE
        from modules.context.sections.memory import _MEMORY_OFF_BLOCK

        monkeypatch.setattr("modules.context.sections.memory.memory_off_note",
                            AsyncMock(return_value=_MEMORY_OFF_BLOCK if memory_off else ""))
        heading = "## What You Know About This User\n\n"
        full = truncate_to_token_budget(heading + "- likes the window seat\n" * 1000, 1450, suffix="")
        ctx = _ctx(query="what do you know about me")
        with patch.object(memory, "_try_context_router", return_value=None), \
                patch.object(memory, "_build_from_smart_memory", return_value=full):
            rendered = await memory.render(ctx)

        section = RenderedSection(name=memory.name, priority=memory.priority, content=rendered,
                                  token_estimate=count_tokens(rendered), max_tokens=memory.max_tokens)
        budget = TokenBudget(total=100_000, reserved_for_response=0, reserved_for_messages=0)
        [kept], _trimmed = TokenBudgetManager().allocate([section], budget)
        assert kept.content == rendered
        assert REMEMBERED_RULE in kept.content
        assert full[len(heading):] in kept.content  # every remembered line, to the last
        assert (_MEMORY_OFF_BLOCK in kept.content) is memory_off


class TestMemorySectionExtractQuery:
    """Tests for the _extract_query helper."""

    def test_extracts_latest_user_message(self):
        ctx = _ctx(messages=[
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "second question"},
        ])
        result = MemorySection._extract_query(ctx)
        assert result == "second question"

    def test_falls_back_to_task_description(self):
        ctx = SectionContext(
            agent=SimpleNamespace(id=1, name="A"),
            workspace_id="ws_1",
            messages=[],
            task_description="Write a report",
            kwargs={},
        )
        result = MemorySection._extract_query(ctx)
        assert result == "Write a report"

    def test_returns_empty_when_nothing_available(self):
        ctx = SectionContext(
            agent=SimpleNamespace(id=1, name="A"),
            workspace_id="ws_1",
            messages=[],
            task_description=None,
            kwargs={},
        )
        result = MemorySection._extract_query(ctx)
        assert result == ""
