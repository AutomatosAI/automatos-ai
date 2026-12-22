# The audit log: signing it, checking it, keeping an anchor

The audit log (`audit_logs`) says who changed what in a workspace, what its agents did, and who decided. This page is
for the person who runs an install or answers for one. The design is PRD-313.

## What it can and cannot show

| What somebody does | Is it shown? |
| --- | --- |
| A bug or a stray script changes or deletes a row | It is refused by the database |
| Somebody with the database's password edits a row, or adds one | Yes, by the check |
| They delete a row, or pretend that an erasure emptied it | Yes, by the check |
| They change a row's date so that retention deletes it, or make the log look older than the key | Yes, by the check. The app's own jobs do not sign for either |
| They cut off the newest part of the log or take all of its seals, or put back an old copy of the database | Only with an anchor that was saved somewhere else |
| They make the whole install look as if it never had a key | Only with an anchor |
| They delete a person's account from the database | The app takes it for a true deletion, and within a day erases who made that person's rows |
| They delete a row within about a minute of its being written | No |
| They control the running application, or have the signing key | Not for new rows. For older ones, only with an anchor |

Rows from before signing was set up are marked "not signed". When a key is first set, the log so far gets a signed seal
within about a minute. The check shows a change made to those rows after that, and nothing about their life before it.

## Set the key

1. Make a key: `openssl rand -hex 32`. It needs at least 32 characters, and they must be random.
2. Set it as `AUDIT_SIGNING_KEY` for the API and for anything else that runs the backend, the same key everywhere. With
   the Helm chart it goes in the Secret (`charts/automatos/README.md`).
3. **Keep a copy where you keep your other keys, and not in the database or its backups.** Without the key, the rows it
   signed cannot be checked.

**The first day counts.** A log from before the key is taken over within a minute of the key being set, and only in the
first day after the first signature. A log without signatures that turns up later is not signed, and the check reports
it: it could have been made by anybody. So give the key to everything that runs the backend at the same time.

Without a key, rows are still kept and sealed. The seals then show a careless change, and not one by somebody who knows
how they are made.

To replace a key, set the new one as `AUDIT_SIGNING_KEY` and add the old one to `AUDIT_SIGNING_KEYS_PREVIOUS`
(separated by commas). Old keys check and never sign. **Keep every old key there.** The newest seal of a quiet
workspace and some receipts outlive the rows, and a workspace that was closed keeps its receipt for good.

**Do not leave an install without its key.** An erasure in a signed log leaves a signed mark, and retention and the
deletion of a workspace leave a signed receipt. With no key set, each of these is refused, and can be run again once it
is. New rows are still written. They wait to be sealed, and the job says so.

If a key is lost, its rows can no longer be checked one by one. They still expire: each seal holds the hash of the one
before, so a seal made with a new key vouches for those before it.

## Check it

An admin checks their own workspace:

```
POST /api/v1/governance/audit/verify
```

The install's operator checks every workspace, from the backend's own folder or container:

```bash
python -m scripts.check_audit_log
```

The answer is `intact`, or what does not agree:

| Kind | What it means |
| --- | --- |
| `altered` | The row is not what was written |
| `missing` | A seal lists the row, and it is gone. Retention did not remove it |
| `not_signed` | The row was written without the key, more than a day after signing began. A pod without the key does this too |
| `key_unknown`, `seal_key_unknown`, `receipt_key_unknown` | Signed with a key that is not set here. Add it to `AUDIT_SIGNING_KEYS_PREVIOUS` |
| `seal_altered`, `seal_missing`, `seal_not_signed` | The same, for a seal |
| `workspace_closed_but_here` | The workspace was gone from the database for a time, and its log was removed as if it had been deleted |
| `anchored_seal_gone` | The log no longer reaches as far as the anchor says it did, is not the same log, or has lost its signatures |
| `anchor_altered` | The anchor itself was changed, so it proves nothing |

It also counts the rows that an erasure emptied and those that expired. Those are not problems: each has a signed
word of its own. A check repairs nothing. Rows and seals that do not agree are not deleted by retention either: they stay
as evidence until somebody has looked. Each check by an admin leaves a row, `audit:checked`.

Each log that nobody checked for a week is checked by itself, and the entries that belong to no workspace each day. The line above the log in Governance, Audit log says when
it was last sealed and checked and what was found, how many entries could not be written in the last 30 days, how many
holds are in force and how long the log is kept (`GET /api/v1/governance/audit/state`). A check that finds a problem
also writes an error to the server's log. Set an alert on "is not what was written": whoever can change the database can
change what the line shows too.

## Who read it

Reading the log leaves an entry, `audit:read`: who, when, and what they looked for. More pages of the same question
within an hour are one reading. A check (`audit:checked`) and an export (`audit:exported`) leave one as well. An export
that cannot be recorded is not given; a reading is, and counts as an entry that could not be written. Somebody who
reads the database itself leaves nothing here.

## Send it to your monitoring

`GET /api/v1/governance/audit/feed` gives the workspace's entries in the order they were sealed, for a monitoring
system or a store that cannot be changed. An admin makes a server key for it under Settings, API keys, with the scope
"Audit log: Read" and no other. That key can read the feed and nothing else.

```bash
curl -H "Authorization: Bearer $AUDIT_FEED_KEY" "$AUTOMATOS_URL/api/v1/governance/audit/feed?limit=500&after=$CURSOR"
```

- `rows` are the entries as they are kept. People and agents are numbers, not names. `next` is the cursor: save it once
  you have saved the rows, and send it as `after` the next time. Leave `after` out to start from the oldest entry.
- While `more` is true, ask again at once, also when `rows` is empty. After that, once a minute is enough: that is how
  often new entries are sealed. An entry that was saved late comes in a later seal, so none is missed.
- `removed` is there when entries before `next` were too old to keep and went before you read them, with the receipts.
  `rows` says how many. It is empty when whole `seals` went, because then nobody can say any more. A receipt that is not
  `verified` has no signature, or one with a key that this install does not have.
- `missing` counts the entries and seals that are gone with no receipt: check the log.
- Status 409 means that the cursor is from another log, for example because the database was put back from a backup.
  Start again without `after`, and leave out what you have by `event_id`.

The line above the log names each key that reads the feed, and says when one is more than a day behind, also
when the key has expired. To take a reader off the line, revoke its key.

What the reader has is a copy, and it holds personal data. **An erasure here does not reach it.** It leaves an entry,
`audit:person_erased`, that comes through the feed and says how many entries were emptied, and never whose. When you
get one, read the feed again from the oldest entry and replace what you have by `event_id`: what was erased comes empty
(GDPR Art. 17 and 19). A store that cannot be changed cannot do this. Before you send the log to one, decide how long it
keeps the entries, and on what ground.

The install's operator gets the entries that belong to no workspace from `GET /api/admin/audit/feed`, in the same form.

## Keep an anchor

An anchor is a small signed list: the newest seal of each workspace. It holds workspace ids, numbers and hashes, and
nothing about people. Save one from time to time **somewhere the database's administrators cannot change**, such as
storage with write-once retention.

- For one workspace: `GET /api/v1/governance/audit/anchor`, and later `{"anchor": <the file>}` in the body of `verify`.
- For the install:

```bash
python -m scripts.check_audit_log --save-anchor anchor-2027-01-04.json
```

```bash
python -m scripts.check_audit_log --anchor anchor-2027-01-04.json
```

An anchor shows changes to what was there when it was saved. The older it is, the less it covers. One from an install
without a key has no signature: it is worth as much as the place it is kept in.

## Hand over evidence

An admin exports their workspace's log from Governance, Audit, or with:

```
POST /api/v1/governance/audit/export
{"since": "2027-01-01T00:00:00Z", "until": "2027-02-01T00:00:00Z"}
```

The answer is a zip file, of at most 200,000 rows: the rows as a spreadsheet and as they are kept, the seals that list
them, the install's own check, an anchor, and a script that checks it all. Whoever gets it unpacks it and runs
`python3 check_audit_export.py` in that folder. It needs Python 3.8 or later, and no account, network or key.

The script finds a row that was changed, taken out or put in without making the hashes agree again. It has no key, so
it lists what it takes on trust. Somebody who knows how the hashes are made can make a changed export agree. The
install that made it can tell for certain, because it signed every file:

```bash
python -m scripts.check_audit_log --export audit-log.zip
```

It exits with 0 when the export is as it was made, 1 when it was changed, and 2 when that cannot be told, because the
export has no signature or its key is not set here.

Each export leaves a row, `audit:exported`, and is not given if that row cannot be written. An export holds personal data, and an erasure does not reach a file that
has left the install: keep a note of who has one.

## Erasure and retention

- When a person is erased, the parts of rows that could point to them are emptied, with the salt that would let
  somebody guess what was there. What happened, and when, stays.
- The database frees that space later, and backups keep the old copy until they expire. Your own backup retention
  decides for how long.
- When a workspace is deleted, its rows and seals are deleted, and one signed receipt stays: how many rows there were,
  from when to when, and the last seal.
- Rows older than the retention window (`AUDIT_RETENTION_DAYS`, 365 by default and never less than 180) are deleted
  each day, with a signed receipt. A legal hold or a longer window of the workspace's own keeps them.

## The logs beside it

The tool, database and credential logs hold more detail than the audit log, and are not sealed or signed. Their rows are
deleted after `AUDIT_RETENTION_DAYS` too. What people asked, the SQL and the error messages in them are cleared sooner:
after `LOG_TEXT_RETENTION_DAYS`, 90 by default and never fewer than 35. Who it was and
from which address stays for as long as the row. This includes the credential log's rows of a
workspace that was deleted, which stay without a name until then. While any legal hold is in force in a workspace, all of
this stays as it is, for the whole workspace. A longer window of a workspace's own is for its audit log only.

## Legal holds

An admin places a hold from Governance, Compliance, on the workspace's whole log or on one person in it, with a reason.
Placing and lifting one asks a hosted person to confirm that it's them. While it is in force:

- Retention leaves the rows it covers: all of them, or those the person made and those that name them.
- Erasing a person it covers waits, in every store and not only in the log. The answer says so (`held`, HTTP 202) and
  gives a reference. So does deleting the workspace: it is closed, and its data is deleted later.
- When somebody else is erased, the rows that also concern a held person keep what they say until the hold is lifted.
- An account that a hold covers, in a workspace the person was part of, stays, with its sign-in, also when its last workspace is deleted.

When the hold is lifted, what waited is done right away, and the daily job tries again what failed. The person who asked
for their erasure must still hear from you within a month, with the reason why it waits (GDPR Art. 12(3) and (4)).

The operator of the install does the same for any workspace, also one that is closed, with
`GET` and `POST /api/admin/workspaces/{id}/legal-holds` and `POST /api/admin/workspaces/{id}/legal-holds/{hold}/lift`.
The workspace's admins see that such a hold is there, not on whom or why, and cannot lift it.

Name a person the way an erasure would: by the email address of their account, or by your own id for a customer. A hold
on an address does not cover rows that know the person only by an id, and the other way round. A hold covers the
workspace's own log, not the operator's log of the install. A hold that is placed while the workspace is being deleted
keeps its log, and may be too late for its files and memories. It stops retention of the logs and these erasures;
other data that people delete in the app, such as a document, is still deleted.

The log says that a hold was placed or lifted, by whom and when, and not on whom or why: that is in the hold, which goes
with the workspace. Once the person is erased, a hold that was lifted no longer says who it was about.

## Keeping the log for longer

A workspace may keep its log for longer than the install does, up to 3,650 days, with a reason. It can never keep it for
less. Personal data may not be kept for longer than its purpose needs (GDPR Art. 5(1)(e)), so the reason should name that
purpose, such as a law that sets a period. The log records each change.

This describes what the product does. It is not legal advice.
