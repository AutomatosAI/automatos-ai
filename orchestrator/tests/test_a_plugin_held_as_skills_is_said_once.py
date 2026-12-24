"""A plugin's content reaches an agent's prompt once.

A plugin's SKILL.md files can be materialized as skills. An agent that holds them is shown them by
the skills section, and the plugins section leaves that plugin out. It asked whether each row it
was given was a tuple; a row from the database is not one, so no plugin was ever left out.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import JSON, Column, ForeignKey, Integer, String, create_engine
from sqlalchemy.orm import Session, declarative_base

from core.security.surface import WIDGET, turn_surface

Base = declarative_base()
AGENT_ID = 7
MATERIALIZED = [31, 32]


class _Plugin(Base):
    __tablename__ = "plugins"
    id = Column(Integer, primary_key=True)
    name = Column(String)
    materialized_skill_ids = Column(JSON)


class _Assigned(Base):
    __tablename__ = "assigned"
    id = Column(Integer, primary_key=True)
    plugin_id = Column(Integer, ForeignKey("plugins.id"))


@pytest.fixture
def rows():
    """Two assigned plugins as a query of two entities returns them, the first materialized."""
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        db.add_all([_Plugin(id=1, name="as-skills", materialized_skill_ids=MATERIALIZED),
                    _Plugin(id=2, name="plain", materialized_skill_ids=None),
                    _Assigned(id=1, plugin_id=1), _Assigned(id=2, plugin_id=2)])
        db.commit()
        yield (db.query(_Assigned, _Plugin).join(_Plugin, _Plugin.id == _Assigned.plugin_id)
               .order_by(_Assigned.id).all())


@pytest.fixture
def section(rows, monkeypatch):
    from core.services import plugin_context_service
    from modules.context.sections.plugins import PluginsSection

    class _Service:
        def __init__(self, db) -> None:
            self.db = db

        def get_assigned_plugins(self, _agent_id):
            return rows

        def build_tier1_summary(self, shown) -> str:
            return " ".join(plugin.name for _assignment, plugin in shown)

        async def build_tier2_content(self, shown, task_context=None, max_plugins=2) -> str:
            return ""

    monkeypatch.setattr(plugin_context_service, "PluginContextService", _Service)
    return PluginsSection()


def _shown(section, *skills) -> str:
    ctx = NS(agent=NS(id=AGENT_ID, skills=list(skills)), db_session=object(), task_description="")
    return asyncio.run(section.render(ctx))


def test_a_plugin_the_agent_holds_as_skills_is_left_to_the_skills_section(section):
    assert _shown(section, NS(id=31, is_active=True), NS(id=32, is_active=True)) == "plain"


def test_a_plugin_whose_skills_the_agent_was_never_given_is_still_shown(section):
    assert _shown(section) == "as-skills plain"
    assert _shown(section, NS(id=99, is_active=True)) == "as-skills plain"


def test_a_skill_that_is_switched_off_is_not_held(section):
    assert _shown(section, NS(id=31, is_active=False), NS(id=32, is_active=True)) == "as-skills plain"


def test_a_plugin_held_only_in_part_is_still_shown(section):
    assert _shown(section, NS(id=31, is_active=True)) == "as-skills plain"


def test_a_widget_turn_is_shown_no_skills_so_the_plugin_stays(section):
    with turn_surface(WIDGET, ("chat",), None, agent_lock=AGENT_ID):
        assert _shown(section, NS(id=31, is_active=True), NS(id=32, is_active=True)) == "as-skills plain"
