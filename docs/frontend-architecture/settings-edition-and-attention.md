# Settings: what the edition has, what needs attention, and your own profile

PRD-293 US-213, US-208 and US-215. Three server routes the Settings section list and the Profile section read or write.

## `GET /api/settings/edition`

What this install's edition offers, so the web app asks the server instead of testing the edition in the browser. Every answer comes from `editions.current()` (`orchestrator/core/editions.py`).

```json
{
  "edition": "local",
  "sign_in": "none",
  "billing": false,
  "session_mode": true,
  "cloud_sync": true,
  "profile_editable": true,
  "multi_person": false,
  "developer": false
}
```

| Field | Capability | local | hosted | enterprise |
|---|---|---|---|---|
| `edition` | the edition's name, for what reports it (About) | `local` | `saas` | `enterprise` |
| `sign_in` | `sign_in` | `none` | `clerk` | `oidc` |
| `billing` | `billing`: the Billing section | no | yes | no |
| `session_mode` | `session_mode`: the Session mode section | yes | no | no |
| `cloud_sync` | `calls_cloud_sync`: the Cloud sync section (whether the Sync is on is its own status read) | yes | no | the operator's setting |
| `profile_editable` | `profile_editable`: Profile is a form; false where the sign-in provider owns the profile | yes | no | no |
| `multi_person` | `multi_person` | no | yes | yes |
| `developer` | the Developer group (API keys, Webhooks, Widget), D20: the editions several people share | no | yes | yes |

Who: any member of the workspace (`members:read`). It names the install's edition and nothing about any workspace.

Client: `getSettingsEdition()` in `frontend/lib/settings/overview.ts`.

## `GET /api/settings/attention`

Each Settings section the caller may see that holds something relied on that cannot work, with the short word drawn beside its name.

```json
{
  "sections": [
    {"section": "models", "word": "No key", "detail": "Auto's model has no key to run with. Add a key for its provider, or choose a model whose provider has one."},
    {"section": "channels", "word": "Not connected", "detail": "Set up and not connected: telegram."}
  ]
}
```

What marks a section, from what the code already checks:

| Section | Word | When |
|---|---|---|
| `auto` | No model | Readiness: no model is chosen for Auto. |
| `models` | No key | Readiness: Auto's model, memory and knowledge search, or web search has no key. |
| `phones-devices` | Not set up | Readiness: the install asks before sending phone notifications, and nobody has answered. |
| `channels` | Not connected | Readiness: the channel chosen for Auto's questions is not connected (none chosen is ready and marks nothing: the questions stay in the app). Or a channel set up in this workspace is not connected: its row is not active and no polling adapter runs it. |

- Readiness findings come from the readiness read's own path (`held_or_checked` in `orchestrator/services/readiness/service.py`): the workspace's held check while it is held, else one check of every item, run under the workspace's lock and held. Settings loads at the same time wait for that one check; later ones reuse it. Saving a setting, a model key, a channel or the answer about phone notifications (`forget`) drops the held check in the process that saved it, so the next load there checks again. Another process sees the change when its own held check lapses, within the check window (60 seconds by default), and so does this one for a change that does not call `forget`. A held check past half its window is renewed after the answer has been sent. An item that timed out or could not be read marks nothing, and the server logs one warning naming it.
- When the channel manager cannot be read, Channels gets no "Not connected" mark from the channel list and the server logs a warning; a channel whose polling adapter could not be asked about is never marked on a guess.
- One entry per section, the first found. The `detail` of a readiness mark is in the request's language (`Accept-Language`, as `GET /api/readiness`).
- Nothing calls outside the install and nothing calls a model.
- Only sections the caller may see are answered: everyone sees the You group, Workspace and Connections; Billing, Credentials and the Developer group are for owners and admins; the Platform group is for the operator. The edition decides Billing, the Developer group, Session mode and Cloud sync as above.
- Only the caller's own workspace is read.

Who: any member of the workspace (`members:read`).

Client: `getSettingsAttention()` in `frontend/lib/settings/overview.ts`.

## `PUT /api/profile`

Where profiles are edited in Automatos (`profile_editable`: the local edition), any member of the workspace (`members:read`, every role) edits their own profile: `name`, `username` and `avatar_url`, on the row `GET /api/profile` reads for them. The body names no person and no workspace field; anything else is refused (422). Where the sign-in provider owns the profile (hosted, enterprise) the write is refused (403) for everyone.
