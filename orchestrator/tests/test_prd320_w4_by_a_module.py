"""PRD-320 US-404: a module brings workflows. A test module is installed, runs and leaves."""
from __future__ import annotations

import uuid
from datetime import timedelta
from types import SimpleNamespace

import pytest

from config import config
from core.models.module_host import ModulePackage, WorkspaceModule
from core.models.workflow_definitions import WorkflowDefinition
from services.module_host import entitlement, switching
from services.module_host.entitlement import Answer, ProviderRegistry
from services.module_host.errors import ManifestRefused
from services.module_host.packages import Actor, PackageRequest, add_package, remove_package
from services.workflow_engine import by_itself, confirm, drafts, start, store, views
from services.workflow_engine.origin import KeptElsewhere
from tests import helpers_prd288_w1_modules as h
from tests.helpers_prd320 import FACTS, flow
from tests.test_prd320_w1_approvals import PATH

pytest_plugins = ("tests.helpers_prd320",)

WAIT = "  - {id: rest, title: Rest, wait: {for: 1h}}\n"
DAILY = 'starts: {by: schedule, at: "0 9 * * *", zone: UTC, with: {repo: acme/shop, pull: 7}}'


class Shipped:
    """A module of one test, in the world's workspace."""

    def __init__(self, world):
        self.world, self.id = world, h.module_id()

    def package(self, files, version="1.0.0"):
        raw = h.manifest(self.id, parts=[h.data_part("workflows", files)], scopes=(), version=version)
        with self.world.sessions() as db:
            add_package(db, PackageRequest(module_id=self.id, manifest=raw, files=files), self._by("owner"))

    def _by(self, who):
        return Actor(workspace_id=self.world.id, user_id=self.world.people[who] if who else None)

    def on(self, who="admin"):
        with self.world.sessions() as db:
            return switching.switch_on(db, self._by(who), db.get(ModulePackage, self.id), ())

    def off(self):
        with self.world.sessions() as db:
            switching.switch_off(db, self._by("admin"), db.get(ModulePackage, self.id))

    def remove(self):
        with self.world.sessions() as db:
            remove_package(db, self.id, self._by("owner"))

    def workflows(self):
        with self.world.sessions() as db:
            return {one.name: SimpleNamespace(id=one.id, version=one.latest_version, archived=one.archived_at is not None, module=one.module_id)
                    for one in db.query(WorkflowDefinition).filter_by(workspace_id=self.world.id)}

    def start(self, name, by="editor"):
        with self.world.sessions() as db:
            person = self.world.people[by]
            run = start.start(db, self.world.id, self.workflows()[name].id, FACTS, start.Starter(person, str(person)))
            db.commit()
            return run.id


@pytest.fixture
def module(world, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    made = Shipped(world)
    yield made
    with world.sessions() as db:
        db.query(WorkspaceModule).filter_by(workspace_id=world.id).delete()
        db.query(ModulePackage).filter_by(module_id=made.id).delete()
        db.commit()


def test_a_module_brings_a_workflow_that_runs_and_when_it_leaves_the_history_stays(module, world):
    module.package({"workflows/rest.yaml": flow(WAIT, name="rest")})
    assert module.workflows() == {}  # nothing before somebody switches it on
    module.on()
    assert (module.workflows()["rest"].version, module.workflows()["rest"].module) == (1, module.id)
    run = module.start("rest")
    assert world.go(run).state == "running"

    module.off()
    with pytest.raises(start.CannotStart, match="which is not on here"):
        module.start("rest")
    world.later += timedelta(hours=1, minutes=1)
    assert world.go(run).state == "finished"  # what was under way ends as it would have

    module.on()
    module.start("rest")
    module.remove()
    with pytest.raises(start.CannotStart, match="which is not on here"):
        module.start("rest")
    with world.sessions() as db:
        assert len(views.runs(db, world.id, definition_id=None, is_open=False, limit=9, offset=0)) == 1 and views.run(db, world.id, run, None)["state"] == "finished"


def test_a_new_version_of_the_module_comes_when_it_is_switched_on_again(module):
    module.package({"workflows/rest.yaml": flow(WAIT, name="rest"), "workflows/other.yaml": flow(WAIT, name="other")})
    module.on()
    module.package({"workflows/rest.yaml": flow(WAIT.replace("1h", "2h"), name="rest")}, version="1.1.0")
    assert module.workflows()["rest"].version == 1  # an install that updates a package changes nothing in a workspace
    def says():
        with module.world.sessions() as db:
            return views.workflow(db, module.world.id, module.workflows()["rest"].id)["kept_elsewhere"]
    assert "has a newer file for it" in says()
    module.off()
    module.on()
    assert "newer" not in says()
    now = module.workflows()
    assert now["rest"].version == 2 and not now["rest"].archived
    assert now["other"].archived  # the module has it no more. Its runs stay
    module.off()
    module.on()
    assert module.workflows()["rest"].version == 2
    module.off()
    module.package({f"workflows/{name}.yaml": flow(WAIT, name=name) for name in ("rest", "other")}, version="1.2.0")
    module.on()
    assert not module.workflows()["other"].archived  # and it is back when the module has it again
    with module.world.sessions() as db:
        shown = views.workflow(db, module.world.id, now["rest"].id)
    assert shown["versions"][0]["came_from"] == {"module": module.id, "version": "1.2.0", "path": "workflows/rest.yaml"}


def test_only_the_module_changes_its_file(module, world):
    module.package({"workflows/rest.yaml": flow(WAIT, name="rest")})
    module.on()
    found, changed = module.workflows()["rest"].id, flow(WAIT.replace("1h", "3h"), name="rest")
    with world.sessions() as db:
        with pytest.raises(KeptElsewhere, match="only that module changes it"):
            store.save(db, world.id, found, changed, saved_by=world.people["owner"], based_on=1)
        with pytest.raises(KeptElsewhere, match="only that module changes it"):
            drafts.make(db, world.id, changed, made_for=world.people["owner"], by_auto=True, definition_id=found)
        good, [one] = store.load(db, world.id, [("rest.yaml", changed)], saved_by=world.people["owner"], dry_run=False)
        assert not good and f"that the module {module.id} brought" in one.error
        assert "only that module changes it" in views.workflow(db, world.id, found)["kept_elsewhere"]


def test_it_never_takes_over_a_workflow_that_is_here(module, world):
    world.save(flow(WAIT, name="rest"))
    module.package({"workflows/new.yaml": flow(WAIT, name="new"), "workflows/rest.yaml": flow(WAIT, name="rest")})
    with pytest.raises(switching.SwitchRefused, match="rest is the name of a workflow here that no module brought"):
        module.on()
    assert set(module.workflows()) == {"rest"} and module.workflows()["rest"].module is None
    with world.sessions() as db:
        assert db.query(WorkspaceModule).filter_by(workspace_id=world.id, is_on=True).count() == 0


@pytest.mark.parametrize("files, why", [
    ({"workflows/a.yaml": "name: a\n"}, r"The workflow file workflows/a.yaml does not work"),
    ({"workflows/a.yaml": flow(WAIT, name="a") + "  - {id: x, title: X}\n"}, r"line \d+"),
    ({"workflows/a.yaml": flow(WAIT, name="same"), "workflows/b.yaml": flow(WAIT, name="same")}, "both called same"),
])
def test_a_package_with_a_file_that_could_never_work_is_refused(module, files, why):
    with pytest.raises(ManifestRefused, match=why):
        module.package(files)


def test_a_check_that_is_not_here_refuses_the_switch_and_names_the_file(module):
    module.package({"workflows/a.yaml": flow("  - {id: x, title: X, check: nobody.has-this, with: {}}\n", name="a")})
    with pytest.raises(switching.SwitchRefused, match="workflows/a.yaml does not work, line .*no check called nobody.has-this"):
        module.on()
    assert module.workflows() == {}


def test_what_changes_something_outside_still_needs_a_second_person(module, world):
    module.package({"workflows/path.yaml": flow(PATH, name="path")})
    module.on("admin")
    with pytest.raises(start.CannotStart, match="has to say"):
        module.start("path")
    found = module.workflows()["path"].id
    with world.sessions() as db:
        with pytest.raises(confirm.CannotConfirm):
            store.let_run(db, world.id, found, 1, world.people["admin"])
        store.let_run(db, world.id, found, 1, world.people["admin2"])
        db.commit()
    assert module.start("path")


def test_nobody_in_particular_cannot_switch_it_on(module):
    module.package({"workflows/rest.yaml": flow(WAIT, name="rest")})
    with pytest.raises(switching.SwitchRefused, match="a person has to switch it on"):
        module.on(None)


def test_a_schedule_of_a_module_rests_while_it_is_off(module, world):
    module.package({"workflows/daily.yaml": flow(WAIT, name="daily").replace("starts: {by: hand}", DAILY)})
    module.on()
    found = module.workflows()["daily"].id
    with world.sessions() as db:
        by_itself.turn_on(db, world.id, found, by=world.people["admin"])
        db.commit()

        def problem():
            db.expire_all()
            return by_itself.view(db, store.definition(db, world.id, found), world.people["admin"])["problem"]
        assert problem() is None
        module.off()
        assert "which is not on here" in problem()
        module.on()
        assert problem() is None


@pytest.mark.parametrize("allowed", [dict(allowed=False, reason="Not in this plan."), dict(allowed=True, read_only=True, reason="Read-only for now.")])
def test_a_module_that_is_not_allowed_any_more_starts_nothing(module, monkeypatch, allowed):
    module.package({"workflows/rest.yaml": flow(WAIT, name="rest")})
    module.on()
    monkeypatch.setattr(entitlement, "may_use", lambda *_a, **_k: Answer(**allowed))
    monkeypatch.setattr("services.module_host.states.may_use", lambda *_a, **_k: Answer(**allowed), raising=False)
    with pytest.raises(start.CannotStart, match="which is not on here"):
        module.start("rest")


def test_two_modules_never_share_a_name(module, world):
    module.package({"workflows/rest.yaml": flow(WAIT, name="rest")})
    module.on()
    other = Shipped(world)
    try:
        other.package({"workflows/rest.yaml": flow(WAIT, name="rest")})
        with pytest.raises(switching.SwitchRefused, match=f"that the module {module.id} brought"):
            other.on()
    finally:
        with world.sessions() as db:
            db.query(ModulePackage).filter_by(module_id=other.id).delete()
            db.commit()
    assert uuid.UUID(str(module.workflows()["rest"].id))
