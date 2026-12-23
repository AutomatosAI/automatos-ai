"""PRD-308 / PRD-309 (23 Dec 2026): a datasource's binding is checked when it changes, not when it is sent again.

Since 23 Dec 2026 only a telemetry credential, or one pinned to its host, may be bound to a datasource. A datasource
bound before then to another credential keeps its binding: the form sends the same ``credential_id`` again with a
rename or a switch-off, and that goes through. Binding it again to a new address, or with another auth mode, is
checked as any binding is; its runs stay refused until it is bound to a telemetry credential.

No network or vault: the datasources are rows of an in-memory SQLite database (``test_prd300_datasource_credentials``'
tables and fixture).
"""
from __future__ import annotations

import pytest

from services.dashboards.telemetry import credential_binding, datasources
from services.dashboards.telemetry.datasources import update_datasource
from services.module_host.module_pages import PageProblem
from tests.test_prd300_datasource_credentials import ANOTHER_TYPE, _credential, _datasource, db  # noqa: F401
from tests.test_prd309_w2_tools_datasources import WS_A, _caller

NOT_FOR_TELEMETRY = credential_binding.NOT_FOR_TELEMETRY.format(type_name="some_app_api_key")


def _bound_before_to_another_credential(session):
    """A datasource bound, before 23 Dec 2026, to a credential not made for telemetry: its row, as it stands."""
    made = _datasource(session, credential_id=_credential(session, 61, 1, {"token": "tok"}))
    other = _credential(session, 62, ANOTHER_TYPE, {"api_key": "app-key"})
    datasources._get_row(session, WS_A, made["id"]).credential_id = other
    session.commit()
    return made["id"], other


@pytest.mark.parametrize("change", [{"name": "Prom renamed"}, {"is_enabled": False}])
def test_a_rename_or_a_switch_off_with_the_same_binding_goes_through(db, change):  # noqa: F811
    datasource_id, other = _bound_before_to_another_credential(db)

    updated = update_datasource(db, _caller(WS_A), datasource_id, {**change, "credential_id": other})

    assert updated["credential_id"] == other
    assert all(updated[field] == value for field, value in change.items())


@pytest.mark.parametrize("change", [{"base_url": "https://prom.example.com/prometheus"}, {"auth_mode": "header"}])
def test_the_same_credential_on_a_new_address_or_auth_mode_is_checked_again(db, change):  # noqa: F811
    datasource_id, other = _bound_before_to_another_credential(db)

    with pytest.raises(PageProblem) as refused:
        update_datasource(db, _caller(WS_A), datasource_id, {**change, "credential_id": other})

    assert refused.value.message == NOT_FOR_TELEMETRY
