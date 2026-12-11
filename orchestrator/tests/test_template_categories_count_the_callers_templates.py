"""The template categories list needs a signed-in caller and counts the tags of
the caller's own workspace's templates, as the templates list beside it does."""
from __future__ import annotations

from types import SimpleNamespace as NS
from uuid import UUID, uuid4


def _template(db, ws, tag):
    from core.models.core import WorkflowTemplate

    db.add(WorkflowTemplate(template_id=f"categories-{uuid4().hex[:8]}", name="Nightly till report",
                            description="Summarise the till.", workspace_id=ws, owner_type="workspace",
                            owner_id=str(ws), created_by="owner@example.test", steps=[{"order": 1}],
                            template_definition={"steps": [], "agents": [], "config": {}, "variables": []},
                            tags=[tag], is_public=True))
    db.flush()


def test_template_categories_need_a_signed_in_caller():
    import api.workflow_templates as templates
    from core.auth.hybrid import get_request_context_hybrid

    route = next(r for r in templates.router.routes if r.path.endswith("/categories/list"))
    assert get_request_context_hybrid in {d.call for d in route.dependant.dependencies}


def test_template_categories_count_only_the_callers_templates(db_session, seed_workspace):
    import api.workflow_templates as templates

    ours, theirs = UUID(seed_workspace()), UUID(seed_workspace())
    our_tag, their_tag = f"ours-{uuid4().hex[:8]}", f"theirs-{uuid4().hex[:8]}"
    _template(db_session, ours, our_tag)
    _template(db_session, theirs, their_tag)

    listed = templates.list_template_categories(ctx=NS(workspace_id=ours), db=db_session)

    assert listed == {"categories": [{"name": our_tag, "count": 1}]}
