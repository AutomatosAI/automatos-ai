/** PRD-291 §4.3 — the Heartbeat tab's words, as the configuration popup had them. */
import { settingsSectionHref } from '@/lib/settings/sections'

export const HEARTBEAT_TITLE = 'Agent Heartbeat'
export const HEARTBEAT_HINT = 'Configure periodic autonomous check-ins for this agent'

export const LOAD_FAILED =
  'The heartbeat settings did not load, so nothing is shown here and nothing will be saved. The Command Center calendar shows what is scheduled.'
export const LOADING = 'Loading heartbeat settings'

export const ENABLE_LABEL = 'Enable Heartbeat'
export const ENABLE_HINT = 'Agent will periodically wake up and check its environment'
export const INTERVAL_LABEL = 'Interval'
export const ACTIVE_HOURS_LABEL = 'Active Hours'
export const INHERIT_HOURS_LABEL = 'Inherit from orchestrator'
export const HOURS_FROM = 'From'
export const HOURS_UNTIL = 'Until'
export const PROMPT_LABEL = 'Heartbeat Prompt'
export const PROMPT_PLACEHOLDER =
  'What should this agent check during heartbeat? e.g. Check for new emails, review pending tickets...'
export const AUTO_ACT_LABEL = 'Auto-Act on Findings'
export const AUTO_ACT_HINT = 'Agent can take action based on heartbeat results'
export const REPORT_TO_LABEL = 'Report To'
export const WEBHOOK_LABEL = 'Webhook URL'
export const WEBHOOK_PLACEHOLDER = 'https://hooks.slack.com/... or any endpoint'
export const REPORT_WORKSPACE_OPTION = 'Workspace notifications'
export const REPORT_AUTO_OPTION = 'Auto (assign ticket)'
export const REPORT_WEBHOOK_OPTION = 'Webhook URL'

export const REPORT_HELP = {
  orchestrator: 'Goes to this workspace\u2019s notification channels, which are set in',
  auto: 'Creates a board ticket assigned to Auto. Auto picks it up on its next tick.',
  webhook: 'Results POSTed as JSON to your URL',
} as const
export const NOTIFICATION_SETTINGS_LINK = 'Notification preferences'
export const NOTIFICATION_SETTINGS_HREF = settingsSectionHref('notifications')

export const RUN_NOW = 'Run Now'
export const RUNNING = 'Running'
export const RUN_USES_SAVED = 'Run Now uses the saved settings, not the changes you have not saved.'
export const RUN_FAILED = 'The heartbeat did not run. Try again.'
export const RUN_DONE = 'Heartbeat executed'
export const RUN_SKIPPED = 'The heartbeat did not run.'
export const RUN_ERRORED = 'The heartbeat ran, but ended in an error. The last result says why.'
/** Why a run was skipped, by the reason the run route answers. */
export const SKIP_REASONS: Readonly<Record<string, string>> = {
  already_running: 'It is already running.',
  outside_active_hours: 'It is outside its active hours.',
  already_ran_this_period: 'It already ran in this period.',
  no_credits: 'This workspace has no credits left.',
}

export const LAST_RESULT_LABEL = 'Last Heartbeat Result'
export const UNKNOWN_TIME = 'Unknown time'
export const NO_DETAILS = 'No details available'
export const SUCCESS_STATUS = 'success'
export const SKIPPED_STATUS = 'skipped'

export const ON = 'On'
export const OFF = 'Off'
