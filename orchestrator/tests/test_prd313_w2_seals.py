"""PRD-313 US-205 — seals, on PostgreSQL: each row is sealed once, a row saved late included; two workers cannot fork
a chain; rows from before get their digests once; and the seals go with their rows."""
from __future__ import annotations

import threading
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.orm import Session

from config import config
from core.database.database import engine
from core.workspaces.audit import AuditLog, AuditService
from core.workspaces.audit_canonical import row_hash, rows_hash, seal_hash
from core.workspaces.audit_maintenance import ERASURE, SEALING, maintenance
from core.workspaces.audit_receipts import AuditReceipt, is_genuine
from core.workspaces.audit_seals import AuditSeal, AuditSealRow
from core.workspaces.audit_signing import NOT_SIGNED, NoKey, check, is_signed_by, known_keys
from services import audit_sealing
from services.audit_erasure import close_workspace, erase_person
from services.audit_retention import sweep_expired_audit_logs
from services.audit_sealing import seal_new_rows
from tests.helpers_audit_rows import forget_every_seal, remove_audit_rows
from tests.helpers_prd313 import committed_world

REFUSED = "refused: an audit row is written once"


@pytest.fixture(autouse=True)
def key(monkeypatch):
    forget_every_seal()
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "seal-" + "k" * 32)
    yield
    forget_every_seal()


@pytest.fixture
def signing_is_not_new(monkeypatch):
    monkeypatch.setattr(audit_sealing, "signing_is_new", lambda *_: False)


@pytest.fixture
def world():
    with committed_world() as made:
        yield made


@pytest.fixture
def db(world):
    with Session(bind=engine) as session:
        yield session


def _rows(db, world, count=1, **fields):
    ids = [AuditService(db).save(world.workspace, None, "agent:updated", **fields).id for _ in range(count)]
    db.rollback()
    return ids


def _before_digests(db, world):
    """A row as they were before rows had digests."""
    old = db.execute(text("INSERT INTO audit_logs (workspace_id, action) VALUES (:ws, 'agent:created') RETURNING id"),
                     {"ws": world.workspace}).scalar_one()
    db.commit()
    return old


def _chain(db, workspace):
    db.rollback()
    db.expire_all()
    return db.query(AuditSeal).filter(AuditSeal.workspace_id == workspace).order_by(AuditSeal.number).all()


def _listed(db, seal):
    return [(r.row_id, r.row_hash, r.signed) for r in
            db.query(AuditSealRow).filter_by(seal_id=seal.id).order_by(AuditSealRow.row_id)]


def _holds(db, seal, before):
    said = {column.name: getattr(seal, column.name) for column in AuditSeal.__table__.columns}
    return (seal.rows_hash == rows_hash(_listed(db, seal)) and seal.hash == seal_hash(said)
            and seal.previous_hash == (before.hash if before else None)
            and is_signed_by(known_keys(), seal.key_id, seal.hash, seal.signature))


def test_new_rows_are_sealed_in_a_chain(db, world):
    first = _rows(db, world, 3)
    seal_new_rows(db)
    second = _rows(db, world, 2, details={"n": 1.5})
    seal_new_rows(db)
    seal_new_rows(db)  # nothing new
    one, two = _chain(db, world.workspace)
    assert ([r[0] for r in _listed(db, one)], [r[0] for r in _listed(db, two)]) == (first, second)
    assert (one.number, two.number, one.rows, two.last_row_id) == (1, 2, 3, second[-1])
    assert _holds(db, one, None) and _holds(db, two, one)


def test_a_row_saved_late_goes_into_the_next_seal(db, world):
    """Its number is lower than one that is sealed already."""
    with Session(bind=engine) as slow:
        late = AuditService(slow).add(world.workspace, None, "agent:updated")
        slow.flush()
        early = _rows(db, world)[0]
        seal_new_rows(db)
        slow.commit()
        late_id = late.id
    assert late_id < early
    seal_new_rows(db)
    assert [[r[0] for r in _listed(db, seal)] for seal in _chain(db, world.workspace)] == [[early], [late_id]]


def test_a_row_saved_a_day_late_is_found_by_the_daily_look(db, world):
    late_id = _rows(db, world)[0]
    then = datetime.now(timezone.utc) - timedelta(days=3)
    audit_sealing._add_seal(db, uuid.uuid4(), [(late_id + 1000, "0", True)], then)
    db.commit()
    assert seal_new_rows(db)["rows"] == 0
    assert seal_new_rows(db, every_row=True)["rows"] >= 1
    assert len(_chain(db, world.workspace)) == 1


def test_a_made_up_seal_does_not_hide_new_rows_from_the_job(db, world):
    db.execute(text("INSERT INTO audit_seals (workspace_id, number, created_at, rows, last_row_id, before_signing, rows_hash, hash, "
                    "key_id, signature) VALUES (gen_random_uuid(), 1, now() - interval '3 days', 1, 1000000000, false, '0', '0', :key, :s)"),
               [{"key": None, "s": None}, {"key": next(iter(known_keys())), "s": "0"}])
    db.commit()
    _rows(db, world)
    assert seal_new_rows(db)["rows"] >= 1 and len(_chain(db, world.workspace)) == 1


def test_an_old_chain_that_turns_up_later_is_not_signed(db, world, signing_is_not_new, monkeypatch):
    """Its signatures were taken away, or somebody made it: whatever it says, the job does not vouch for it."""
    with monkeypatch.context() as without:
        without.setattr(config, "AUDIT_SIGNING_KEY", "")
        _rows(db, world)
        seal_new_rows(db)
    _rows(db, world)
    with pytest.raises(audit_sealing.NotAllSealed):
        seal_new_rows(db)
    assert [seal.signature for seal in _chain(db, world.workspace)] == [None]


def test_when_signing_begins_a_signed_row_gets_no_mark(db, world, monkeypatch):
    """An erasure in it would have left one."""
    row_id = AuditService(db).save(world.workspace, world.person, "agent:updated").id
    with monkeypatch.context() as without:
        without.setattr(config, "AUDIT_SIGNING_KEY", "")
        seal_new_rows(db)
    with maintenance(db, ERASURE):
        db.execute(text("UPDATE audit_logs SET user_id = NULL, actor_salt = NULL, actor_erased = true WHERE id = :id"), {"id": row_id})
    db.commit()
    seal_new_rows(db)
    assert _chain(db, world.workspace)[-1].signature
    assert db.execute(text("SELECT actor_mark FROM audit_logs WHERE id = :id"), {"id": row_id}).scalar_one() is None


@pytest.mark.parametrize("job", ["erasure", "retention", "closing"])
def test_nothing_goes_from_a_signed_log_without_a_key(db, world, monkeypatch, job):
    """Not even from its rows that have no signature: no receipt could be told from one that was made up."""
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "")
    db.add(AuditLog(workspace_id=world.workspace, user_id=world.person, action="agent:updated", created_at=datetime(2020, 1, 1)))
    db.commit()
    seal_new_rows(db)
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "seal-" + "k" * 32)
    seal_new_rows(db)
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "")
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEYS_PREVIOUS", "seal-" + "k" * 32)
    with pytest.raises(NoKey):
        {"erasure": lambda: erase_person(db, world.person), "retention": lambda: sweep_expired_audit_logs(db),
         "closing": lambda: close_workspace(db, world.workspace)}[job]()
    db.rollback()
    (row,) = world.rows("agent:updated")
    assert row.user_id == world.person


def test_signing_waits_for_an_erasure_by_a_worker_without_a_key(db, world, monkeypatch):
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "")
    AuditService(db).save(world.workspace, world.person, "agent:updated")
    seal_new_rows(db)
    erase_person(db, world.person)  # not saved yet
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "seal-" + "k" * 32)

    def sign():
        with Session(bind=engine) as own:
            seal_new_rows(own)

    signing = threading.Thread(target=sign)
    signing.start()
    signing.join(1)
    waited = signing.is_alive()
    db.commit()
    signing.join(20)
    (row,) = world.rows("agent:updated")
    assert waited and row.actor_erased and row.actor_mark and _chain(db, world.workspace)[-1].signature


def test_two_workers_cannot_fork_a_chain(db, world, monkeypatch):
    """Both have found the same rows before either seals them."""
    ids, met, failed = _rows(db, world, 5), threading.Barrier(2, timeout=20), []

    def work():
        try:
            with Session(bind=engine) as own:
                met.wait()
                audit_sealing._seal(own, uuid.UUID(world.workspace), ids, datetime.now(timezone.utc))
                own.commit()
        except Exception as error:
            failed.append(error)

    workers = [threading.Thread(target=work) for _ in range(2)]
    [worker.start() for worker in workers]
    [worker.join(30) for worker in workers]
    (seal,) = _chain(db, world.workspace)
    assert failed == [] and seal.rows == 5


def test_the_database_refuses_a_second_seal_in_one_place_or_a_row_twice(db, world):
    ids = _rows(db, world, 2)
    seal_new_rows(db)
    (seal,) = _chain(db, world.workspace)
    with pytest.raises(IntegrityError):
        db.execute(text("INSERT INTO audit_seals (workspace_id, number, rows, last_row_id, before_signing, rows_hash, hash) "
                        "VALUES (:ws, 1, 1, 1, false, '0', '0')"), {"ws": world.workspace})
    db.rollback()
    with pytest.raises(IntegrityError):
        db.execute(text("INSERT INTO audit_seal_rows (seal_id, row_id, row_hash, signed) VALUES (:s, :r, '0', true)"),
                   {"s": seal.id, "r": ids[0]})
    db.rollback()


def test_rows_with_no_workspace_have_a_chain_of_their_own(db, world):
    row = AuditLog(workspace_id=None, action="gdpr:erasure", actor_type="system")
    db.add(row)
    db.commit()
    row_id = row.id
    seal_new_rows(db)
    chain = db.query(AuditSeal).filter(AuditSeal.workspace_id.is_(None)).order_by(AuditSeal.number).all()
    assert row_id in [r[0] for r in _listed(db, chain[-1])]
    assert [seal.number for seal in chain] == list(range(chain[0].number, chain[0].number + len(chain)))


def test_a_row_from_before_gets_its_digests_once_and_no_signature(db, world):
    old = db.execute(text("INSERT INTO audit_logs (workspace_id, action, resource_name, details) "
                          "VALUES (:ws, 'agent:created', 'Éloïse', '{\"n\": 1e2}') RETURNING id"), {"ws": world.workspace}).scalar_one()
    db.commit()
    new = _rows(db, world)[0]
    seal_new_rows(db)
    row = dict(db.execute(text("SELECT * FROM audit_logs WHERE id = :id"), {"id": old}).mappings().one())
    assert row["event_id"] and row["signature"] is None and check(row, known_keys()) == NOT_SIGNED
    (seal,) = _chain(db, world.workspace)
    assert [(r[0], r[2]) for r in _listed(db, seal)] == [(old, False), (new, True)] and _holds(db, seal, None)
    with maintenance(db, SEALING), pytest.raises(DBAPIError, match=REFUSED), db.begin_nested():
        db.execute(text("UPDATE audit_logs SET content_digest = '0' WHERE id = :id"), {"id": old})


def test_sealing_may_give_digests_and_change_nothing_else(db, world):
    old = _before_digests(db, world)
    with maintenance(db, SEALING):
        for change in ("action = 'agent:deleted'", "user_id = 1", "signature = '0'", "actor_digest = '0'"):
            with pytest.raises(DBAPIError, match=REFUSED), db.begin_nested():
                db.execute(text(f"UPDATE audit_logs SET {change} WHERE id = :id"), {"id": old})
    db.rollback()


def test_sealing_cannot_put_a_salt_back(db, world):
    old = _before_digests(db, world)
    with maintenance(db, ERASURE):
        db.execute(text("UPDATE audit_logs SET actor_erased = true WHERE id = :id"), {"id": old})
    with maintenance(db, SEALING), pytest.raises(DBAPIError, match=REFUSED), db.begin_nested():
        db.execute(text("UPDATE audit_logs SET event_id = gen_random_uuid(), actor_salt = '0' WHERE id = :id"), {"id": old})


def test_an_older_row_that_was_erased_first_keeps_no_salt(db, world):
    db.execute(text("INSERT INTO audit_logs (workspace_id, user_id, action, details) VALUES (:ws, :p, 'agent:created', '{}')"),
               {"ws": world.workspace, "p": world.person})
    erase_person(db, world.person)
    db.commit()
    seal_new_rows(db)
    (row, said) = [dict(r) for r in db.execute(text("SELECT * FROM audit_logs WHERE workspace_id = :ws ORDER BY id"), {"ws": world.workspace}).mappings()]
    assert said["action"] == "audit:person_erased"
    assert (row["actor_salt"], row["actor_erased"], check(row, known_keys())) == (None, True, NOT_SIGNED)
    assert row["actor_mark"] and row["content_mark"] is None  # a part that is emptied from now on has no such mark


def test_an_erasure_after_the_seal_leaves_its_hash_good(db, world):
    AuditService(db).save(world.workspace, world.person, "agent:updated", details={"email": world.email})
    seal_new_rows(db)
    erase_person(db, world.person)
    db.commit()
    (seal,) = _chain(db, world.workspace)
    row = dict(db.execute(text("SELECT * FROM audit_logs WHERE id = :id"), {"id": seal.last_row_id}).mappings().one())
    assert _listed(db, seal)[0][1] == row_hash(row) and row["details"] == {}


@pytest.mark.parametrize("table", ["audit_seals", "audit_seal_rows"])
@pytest.mark.parametrize("statement", ["UPDATE {t} SET {c} = {c}", "DELETE FROM {t}", "TRUNCATE {t} CASCADE"])
def test_a_seal_cannot_be_changed_or_removed(db, world, table, statement):
    _rows(db, world)
    seal_new_rows(db)
    with pytest.raises(DBAPIError, match=REFUSED), db.begin_nested():
        db.execute(text(statement.format(t=table, c="rows" if table == "audit_seals" else "row_hash")))
    db.rollback()


def test_a_closed_workspace_takes_its_seals_and_the_receipt_names_the_last(db, world):
    _rows(db, world)
    seal_new_rows(db)
    _rows(db, world)
    seal_new_rows(db)
    last = _chain(db, world.workspace)[-1]
    number, said = last.number, last.hash
    close_workspace(db, world.workspace)
    db.commit()
    assert _chain(db, world.workspace) == []
    receipt = db.query(AuditReceipt).filter_by(workspace_id=world.workspace).one()
    assert receipt.body["last_seal"] == {"number": number, "hash": said}


def _aged(db, world, days):
    """A row and its seal, ``days`` old."""
    then = datetime.now(timezone.utc) - timedelta(days=days)
    db.add(AuditLog(workspace_id=world.workspace, action="agent:updated", created_at=then.replace(tzinfo=None)))
    db.commit()
    seal_new_rows(db, every_row=True, now=then)


def _force(statement, **values):
    """With the guard off."""
    with engine.begin() as conn:
        conn.execute(text("SET LOCAL session_replication_role = 'replica'"))
        conn.execute(text(statement), values)


@pytest.mark.parametrize("change", ["row", "row and list", "row, list and seal"])
def test_a_row_whose_date_was_changed_does_not_expire(db, world, change):
    """The sweep would sign a receipt for it, and nobody could tell that it was made to go."""
    _aged(db, world, 900)
    young = _rows(db, world)[0]
    seal_new_rows(db)
    _force("UPDATE audit_logs SET created_at = '2000-01-01' WHERE id = :id", id=young)
    row = dict(db.execute(text("SELECT * FROM audit_logs WHERE id = :id"), {"id": young}).mappings().one())
    if change != "row":
        _force("UPDATE audit_seal_rows SET row_hash = :h WHERE row_id = :id", id=young, h=row_hash(row))
    if change == "row, list and seal":
        _force("UPDATE audit_seals SET created_at = '2000-01-02', rows_hash = :h WHERE workspace_id = :ws AND number = 2",
               ws=world.workspace, h=rows_hash([(young, row_hash(row), True)]))
    assert sweep_expired_audit_logs(db)["total_deleted"] >= 1  # the one that did
    assert [each.id for each in world.rows("agent:updated")] == [young]
    assert 2 in [seal.number for seal in _chain(db, world.workspace)]


def test_seals_that_were_changed_do_not_expire(db, world):
    for days in (900, 20, 1):
        _aged(db, world, days)
    remove_audit_rows(db, "workspace_id = CAST(:ws AS uuid)", ws=world.workspace)
    db.commit()
    _force("UPDATE audit_seals SET created_at = '2000-01-01' WHERE workspace_id = :ws AND number = 2", ws=world.workspace)
    sweep_expired_audit_logs(db)
    assert [seal.number for seal in _chain(db, world.workspace)] == [1, 2, 3]


def test_a_log_whose_key_was_lost_expires_once_a_new_key_has_sealed(db, world, monkeypatch):
    """The next seal holds the hash of the one before."""
    _aged(db, world, 900)
    _aged(db, world, 800)
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "another-" + "k" * 32)
    sweep_expired_audit_logs(db)
    assert len(world.rows("agent:updated")) == 2
    seal_new_rows(db)  # the summary of another sweep, or any other row
    _rows(db, world)
    seal_new_rows(db)
    sweep_expired_audit_logs(db)
    assert len(world.rows("agent:updated")) == 1


def test_the_oldest_seals_go_when_all_their_rows_have(db, world):
    for days in (900, 800, 700, 1):
        _aged(db, world, days)
    third = _chain(db, world.workspace)[2]
    number, said = third.number, third.hash
    sweep_expired_audit_logs(db)
    chain = _chain(db, world.workspace)
    assert [seal.number for seal in chain] == [4]
    receipts = {r.kind: r.body for r in db.query(AuditReceipt).filter_by(workspace_id=world.workspace)}
    assert receipts == {"seals_expired": {"through": number, "hash": said}}  # no seal lists an expired row any more
    assert chain[0].previous_hash == said  # the receipt says where the chain starts


def test_a_row_that_stays_keeps_every_seal_after_it(db, world):
    for days in (900, 800, 700):
        _aged(db, world, days)
    kept = _chain(db, world.workspace)[1].last_row_id
    remove_audit_rows(db, "workspace_id = CAST(:ws AS uuid) AND id <> :kept", ws=world.workspace, kept=kept)
    db.commit()
    audit_sealing.drop_expired_seals(db, datetime.now(timezone.utc) - timedelta(days=365))
    assert [seal.number for seal in _chain(db, world.workspace)] == [2, 3]


def test_a_seal_inside_the_window_stays_when_its_rows_were_removed(db, world):
    """Or the sweep itself would hide that somebody removed them, behind a receipt it signs."""
    for days in (900, 20, 15, 1):
        _aged(db, world, days)
    remove_audit_rows(db, "workspace_id = CAST(:ws AS uuid) AND created_at < now() - interval '10 days'", ws=world.workspace)
    db.commit()
    sweep_expired_audit_logs(db)
    assert [seal.number for seal in _chain(db, world.workspace)] == [2, 3, 4]


def test_a_chain_that_cannot_be_sealed_does_not_stop_the_others(db, world, monkeypatch):
    with committed_world() as other:
        ids = _rows(db, world) + _rows(db, other)
        real = audit_sealing._seal

        def seal(session, workspace_id, *rest):
            if str(workspace_id) == str(world.workspace):
                session.execute(text("SELECT 1/0"))
            return real(session, workspace_id, *rest)

        monkeypatch.setattr(audit_sealing, "_seal", seal)
        with pytest.raises(audit_sealing.NotAllSealed, match="1 chain"):
            seal_new_rows(db)
        assert len(ids) == 2 and _chain(db, world.workspace) == [] and len(_chain(db, other.workspace)) == 1
        monkeypatch.setattr(audit_sealing, "_seal", real)
        seal_new_rows(db)
        assert len(_chain(db, world.workspace)) == 1


def test_a_workspace_whose_rows_all_expired_takes_its_seals_too(db, world):
    _aged(db, world, 900)
    remove_audit_rows(db, "workspace_id = CAST(:ws AS uuid)", ws=world.workspace)
    db.commit()
    (seal,) = _chain(db, world.workspace)
    said = {"number": seal.number, "hash": seal.hash}
    assert close_workspace(db, world.workspace) == 0
    db.commit()
    assert _chain(db, world.workspace) == []
    receipt = db.query(AuditReceipt).filter_by(workspace_id=world.workspace).one()
    assert (receipt.kind, receipt.body["rows"], receipt.body["last_seal"]) == ("workspace_closed", 0, said)


def test_a_row_an_erasure_holds_is_sealed_by_the_next_run(db, world):
    old = _before_digests(db, world)
    with engine.connect() as erasing:
        erasing.execute(text("SELECT id FROM audit_logs WHERE id = :id FOR UPDATE"), {"id": old})
        seal_new_rows(db)
        assert _chain(db, world.workspace) == []
        erasing.rollback()
    seal_new_rows(db)
    assert len(_chain(db, world.workspace)) == 1


def test_the_newest_seal_stays_for_the_next_to_follow(db, world):
    _aged(db, world, 900)
    db.commit()
    remove_audit_rows(db, "workspace_id = CAST(:ws AS uuid)", ws=world.workspace)
    db.commit()
    audit_sealing.drop_expired_seals(db, datetime.now(timezone.utc))
    assert [seal.number for seal in _chain(db, world.workspace)] == [1]


def test_the_first_key_signs_what_was_there(db, world, monkeypatch):
    """A seal, a receipt and an erased part from before there was a key; and a workspace with nothing new to seal."""
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "")
    db.add(AuditLog(workspace_id=world.workspace, action="agent:updated", created_at=datetime(2020, 1, 1)))
    db.commit()
    AuditService(db).save(world.workspace, world.person, "agent:updated")
    seal_new_rows(db)
    erase_person(db, world.person)
    db.commit()
    audit_retention_receipt = sweep_expired_audit_logs(db)
    assert audit_retention_receipt["total_deleted"] >= 1
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "seal-" + "k" * 32)
    seal_new_rows(db)
    first, *_, last = _chain(db, world.workspace)
    assert first.signature is None and _holds(db, last, _chain(db, world.workspace)[-2])
    began = next(seal for seal in _chain(db, world.workspace) if seal.signature)
    assert began.rows == 0 and began.previous_hash == _chain(db, world.workspace)[began.number - 2].hash
    receipts = db.query(AuditReceipt).filter_by(workspace_id=world.workspace).all()
    assert {r.kind for r in receipts} == {"rows_expired", "person_erased"} and all(is_genuine(r, known_keys()) for r in receipts)
    erased = db.execute(text("SELECT * FROM audit_logs WHERE workspace_id = :ws AND actor_erased"), {"ws": world.workspace}).mappings().one()
    assert erased["actor_mark"] and check(erased, known_keys()) == NOT_SIGNED
    count = len(_chain(db, world.workspace))
    seal_new_rows(db)
    assert len(_chain(db, world.workspace)) == count  # it begins once


def test_a_signed_chain_is_not_sealed_without_a_key(db, world, monkeypatch):
    _rows(db, world)
    seal_new_rows(db)
    _rows(db, world)
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "")
    with pytest.raises(audit_sealing.NotAllSealed):
        seal_new_rows(db)
    assert len(_chain(db, world.workspace)) == 1
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "seal-" + "k" * 32)
    seal_new_rows(db)
    assert len(_chain(db, world.workspace)) == 2


def test_the_seals_of_one_chain_are_found_by_their_index(db, world):
    """That they can be: in a table this small, the database may read or sort all of it instead."""
    for another_way in ("enable_seqscan", "enable_bitmapscan", "enable_sort"):
        db.execute(text(f"SET LOCAL {another_way} = off"))
    for statement in (audit_sealing._LAST_SEAL, audit_sealing._FIRST_TO_KEEP):
        for workspace in (world.workspace, None):
            values = {**audit_sealing._chain(workspace), "cutoff": datetime.now(timezone.utc)}
            plan = "\n".join(db.execute(text(f"EXPLAIN {statement.text}"), {k: v for k, v in values.items() if f":{k}" in statement.text}).scalars())
            assert "ux_audit_seals_place" in plan and "Sort" not in plan, plan


def test_without_a_key_a_seal_has_no_signature(db, world, monkeypatch):
    monkeypatch.setattr(config, "AUDIT_SIGNING_KEY", "")
    _rows(db, world)
    seal_new_rows(db)
    (seal,) = _chain(db, world.workspace)
    assert (seal.signature, seal.key_id, seal.before_signing) == (None, None, False) and seal.hash
