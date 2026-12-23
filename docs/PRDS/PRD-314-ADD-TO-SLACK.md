# PRD-314: Add to Slack in one click

**Status:** Built, 22 Dec 2026; not yet tried with a real Slack app (§7). The owner approved building it; the decisions in §8 are built as recommended and stand unless he changes them.
**Grounded on:** `main @ 7f8696b9a`. **Type:** Extension of the Slack channel (PRD-55, PRD-008-A.4).
**Takes over:** the Slack item in PRD-304 §5.2.4. WhatsApp, Discord and Telegram stay there.

## 1. Problem

To connect Slack today, a person creates their own Slack app, copies a bot token and a signing secret out of its settings, and pastes Automatos's address into its Event Subscriptions. That is a developer's job. A small business owner stops there.

## 2. What a person gets

1. In **Settings → Channels**, Slack has an **Add to Slack** button.
2. Slack asks which Slack workspace, shows what Automatos may do, and they press Allow.
3. They return to Channels, where Slack is connected and shows the Slack workspace's name.
4. They invite the bot to a channel and mention it, or send it a direct message. It answers in the thread.

Pressing Cancel in Slack returns them to Channels with a plain message and nothing saved.

## 3. What exists and is reused

| Piece | Where |
|---|---|
| Channel rows, facts and actions | `channel_connections`, `orchestrator/api/channels.py`, `channels/facts.py` |
| Sending and token check | `channels/drivers/slack.py` |
| Slack's v0 signature check, event de-duplication, trust gate and routing | `orchestrator/api/webhooks.py`, `services/ingress_gate.py` |
| Single-use OAuth state bound to workspace and person | `core/credentials/drivers/oauth2_pkce.py` |
| Encryption of stored secrets | `core/credentials/encryption.py` |
| The Channels screen | `frontend/components/settings/sections/channels/` |

## 4. Design

### 4.1 Settings
`SLACK_CLIENT_ID`, `SLACK_CLIENT_SECRET` and `SLACK_SIGNING_SECRET`, in `config.py`. The button appears only when all three are set. An install without them keeps today's form, so self-hosted installs are unaffected, and may use their own Slack app the same way. The existing form stays available beside the button.

### 4.2 Connecting
- `POST /api/channels/slack/oauth/start` returns Slack's authorise address. `POST /api/channels/slack/oauth/callback` takes the `code` and `state` from the web page Slack returns to.
- Both need a signed-in person with `workspace:manage` and step-up, and refuse server keys.
- The state is random, single-use, lasts 10 minutes, and is bound to the workspace and the person. The redirect address is an exact match built from `FRONTEND_URL`.
- The code is exchanged at `oauth.v2.access`. The answer is validated, including `app_id`, `team.id` and the granted scopes, before anything is saved.
- The bot token is saved encrypted. It is never returned, logged or put in an error.
- **Where Automatos's own messages go** (notifications, questions): a direct message to the person who pressed Allow, whom Slack names in its answer (`authed_user.id`). Slack takes a person's id as the `channel` of `chat.postMessage` with `chat:write`, so no other scope is needed. A `default_channel` an admin sets wins. A message sent to the bot never changes it. If Slack names nobody, there is no default until an admin sets one.
- **Scopes:** `app_mentions:read`, `chat:write`, `im:history`. Automatos reads only messages that mention it and direct messages, never whole channels.

### 4.3 Receiving
- One address for the shared app: `POST /api/webhooks/slack/events`. The signature is checked with `SLACK_SIGNING_SECRET` over the raw body before the body is parsed, including for Slack's address check.
- The Slack team id selects the connection, and so the workspace. An unknown team gets a 200 and nothing runs.
- Slack expects an answer within 3 seconds, so the route acknowledges at once and the work runs after. Slack's retries are dropped by `event_id`.
- The work is a durable job (PRD-276, kind `slack.event`), keyed by `event_id`, so a retry is dropped for as long as finished jobs are kept (`JOBS_RETENTION_DAYS`, 7 days). It needs `JOBS_ENABLED` and a process with the `worker` role, both on by default. The event is saved before Slack is answered; if it cannot be saved, the answer is a 500 and Slack sends it again.
- **If the process restarts:** a message still waiting is run by the next worker. A message being worked on is not run a second time, because its agent may already have acted: the person is asked, in the thread, to send it again. The message's text is removed from the job when it ends.
- A queued message carries its Slack team's id, and every reply, first send or later, goes out only while the connection is still that team's. If the connection has since been used for another Slack team, the message is discarded; after a reconnect to the same team it runs.
- Slack puts a message's words in its text, its blocks or its attachments (a forwarded message is one). All of them are read in one place, before the message is queued, and only the result is kept: what the trust gate reads is exactly what the agent is given. An event with no words and no file is not queued. Words Slack says twice are kept once: two pieces are the same only when their words, symbols and the places of their spaces match, whatever the formatting, so `x + y` and `x - y` are both kept. The blocks' repeats of parts of the text are dropped; an attachment is dropped only when it is the whole of an earlier piece.
- After that, the message takes the path every Slack message takes today: trust gate, routing, reply in the thread. The common part of `webhooks.py` is extracted and called by both routes, not copied.
- If a platform tool's agent fails after it has started, the person is told it failed; the message does not go on to another agent. This holds at the workspace address too.
- **If Slack does not take a reply** (an agent's, a platform tool's, a Playbook's notice, or the request to send a message again), for a reason that may pass (a timeout, a network error, a rate limit, a fault at Slack), the reply is saved as a job of its own (`slack.reply`) and only the send is repeated: the agent is not run again. There are up to four more attempts, the first after about 30 seconds and the next 2, 10 and 30 minutes apart; then it is given up and logged. The saved words are removed from the job when it ends, sent or not. A reply is not sent once the channel is disconnected, or used for another Slack team. A reply Slack will not take at all (the bot is not in the channel, the token is no good) is logged and not tried again. After a timeout Slack may already have posted the reply, so the person can see it twice.
- The bot's own messages and other bots' are ignored.

### 4.4 One Slack workspace, one Automatos workspace
A Slack team is connected to one Automatos workspace at a time, held by a unique index. A second attempt is refused with a message that does not name the other workspace; its new token is not revoked, because Slack gives one team one bot token and revoking it would break the first connection. Reconnecting from the same workspace updates the row and keeps its default agent, trust setting and default channel. A disconnected row used for a different Slack team keeps only its default agent. Two installs of one workspace finishing at the same moment are saved one after the other, so each keeps its own connection.

### 4.5 Disconnecting
- Disconnecting in Automatos revokes the token at Slack (`auth.revoke`) and removes the row. If Slack cannot be reached, the row is still removed and the person is told how to remove the app in Slack.
- When someone removes the app in Slack (`app_uninstalled` or `tokens_revoked`), the channel shows as disconnected, with Add to Slack offered again. A removal from before the last connect or reconnect is ignored; a Test or a settings change does not count as one.

## 5. Security rules

- A new connection starts at the trust gate's strict setting, as every channel does.
- A message with only a file is held unless the connection allows everything: a file's name is not the message. Automatos sees a file's name and does not open the file, so it does not ask Slack for `files:read`.
- No request changes a workspace on an unverified body. Verification fails closed when the signing secret is missing.
- Queries are scoped to the workspace, except the one lookup by Slack team id, which happens only after the signature is verified.
- Connecting and disconnecting are audited, without the token. The record is written in the same transaction as the change: if it cannot be written, nothing changes (a removal told by Slack is answered with a 500, so Slack sends it again).

## 6. What the maintainer does in Slack

A runbook, `docs/runbooks/slack-app.md`, holds a paste-ready app manifest and these steps: create the app from the manifest, put the three values in the API's environment, restart, and turn on public distribution so that other Slack workspaces can install it. A Slack Marketplace listing is a separate, later step and is not needed for the button to work.

## 7. Done when

- Backend tests cover: button hidden without settings; state reuse, expiry, another person and another workspace; Slack refusing the code; missing scopes; the token encrypted at rest and absent from responses and logs; a bad, missing or stale signature; an unknown team; a duplicate event; the 3-second acknowledgement; bot messages ignored; a second workspace refused; reconnect keeping its settings; both disconnect paths; server-key refusal and step-up; words in the text, blocks and attachments, and file-only and empty messages, in strict and allow-all; an inbound message never changing where Automatos's own messages go.
- The existing pasted-token Slack tests pass unchanged.
- Frontend tests cover the button, the return page's success, cancel and failure, and the disconnected state.
- **Needs the real Slack app:** one connection, one mention answered in a thread, and one disconnect. The pull request says plainly if that has not been done.

## 8. Decisions

| # | Question | Built as |
|---|---|---|
| D1 | One shared app, or one per install? | One shared app on hosted; a self-hosted install can set its own three values |
| D2 | Which messages does it read? | Mentions and direct messages only |
| D3 | Can one Slack workspace serve several Automatos workspaces? | Not in this version |
| D4 | Remove the pasted-token form? | Keep it: existing connections and self-hosted installs use it |
