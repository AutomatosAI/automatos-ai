# The Slack app behind Add to Slack (PRD-314)

**For:** whoever runs the install. **Time:** about 20 minutes. **You need:** a Slack workspace where you may create apps, and the API's and the web app's public `https` addresses.

One Slack app serves the whole install. It is created once, by hand, in Slack. Until its three values are set, the Add to Slack button is not shown and the form for pasting a token stays as it is.

These steps have not been run against a real Slack app yet. Slack moves its menus; if something is not where this page says, look for the same words nearby.

## Before you start

- `FRONTEND_URL` on the API is the web app's `https` address. Slack returns people there.
- The API runs background jobs: `JOBS_ENABLED` is on and a process has the `worker` role. Both are the default.
- The API's stored-secrets key (`CREDENTIAL_ENCRYPTION_KEY` or the key file) is set and backed up. Slack tokens are encrypted with it.

## 1. Create the app from the manifest

1. Go to `https://api.slack.com/apps`, choose **Create New App**, then **From a manifest**.
2. Pick the Slack workspace that will own the app.
3. Paste this, with your own two addresses in place of `app.example.com` and `api.example.com`:

```yaml
display_information:
  name: Automatos
  description: Mention Automatos or send it a direct message, and it answers in the thread.
features:
  app_home:
    home_tab_enabled: false
    messages_tab_enabled: true
    messages_tab_read_only_enabled: false
  bot_user:
    display_name: Automatos
    always_online: true
oauth_config:
  redirect_urls:
    - https://app.example.com/tools/slack/callback
  scopes:
    bot:
      - app_mentions:read
      - chat:write
      - im:history
      - files:read
settings:
  event_subscriptions:
    request_url: https://api.example.com/api/webhooks/slack/events
    bot_events:
      - app_mention
      - message.im
      - app_uninstalled
      - tokens_revoked
  org_deploy_enabled: false
  socket_mode_enabled: false
  token_rotation_enabled: false
```

4. Check the summary and choose **Create**.

Leave token rotation off: it makes bot tokens expire, which Automatos does not support and refuses to save.

## 2. Give the API its three values

In the app's **Basic Information**, under **App Credentials**, copy:

| In Slack | On the API |
|---|---|
| Client ID | `SLACK_CLIENT_ID` |
| Client Secret | `SLACK_CLIENT_SECRET` |
| Signing Secret | `SLACK_SIGNING_SECRET` |

Put them in the API's environment (on Docker Compose, in `.env` beside `docker-compose.yml`) and restart the API. Never paste the two secrets into a chat, a file in the repository or a ticket.

## 3. Verify the address for events

Slack checks this address by calling it, and Automatos refuses the call until the signing secret is set. So do this after the restart.

1. In the app's settings, open **Event Subscriptions**.
2. Beside the Request URL, choose **Retry** or **Verify**. It should say **Verified**.
3. Save if Slack asks.

If it fails: check that the address is reachable from the internet, that the API restarted with the new values, and that the signing secret is this app's.

## 4. Turn on public distribution

Without this, only the Slack workspace that owns the app can install it.

1. Open **Manage Distribution**.
2. Under **Share Your App with Other Workspaces**, complete the checklist.
3. Choose **Activate Public Distribution**.

A Slack Marketplace listing is a separate, later step. The button works without it.

## 5. Try it

1. In Automatos, open **Settings → Channels** and choose **Add to Slack**.
2. Pick a Slack workspace and press **Allow**. You return to Channels, and Slack shows as connected with that workspace's name.
3. In Slack, send the bot a direct message. A new connection holds every message for approval, so it answers that an operator must approve it, and the message appears in Automatos's questions. Change the channel's trust setting to let messages through.
4. Invite the bot to a channel and mention it. It answers in the thread.
5. In Automatos, choose **Disconnect**. The app disappears from that Slack workspace's apps, or Automatos tells you how to remove it.

## Good to know

- **Who gets Automatos's own messages.** Notifications and questions go as a direct message to the person who pressed Allow. To send them to a channel, set the connection's `default_channel` and invite the bot there.
- **One Slack workspace, one Automatos workspace.** A second is refused until the first disconnects or someone removes the app in Slack.
- **A restart.** Messages still waiting are answered afterwards. For one being worked on, the person is asked to send it again.
- **Changing the scopes** in Slack does not change existing connections: people press Add to Slack again.
- **Replacing the signing or client secret** in Slack: put the new value on the API and restart. Existing connections keep working.
