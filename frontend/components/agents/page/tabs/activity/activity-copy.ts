/**
 * PRD-291 §4.3 (US-104, D13, D17) — the Activity tab's words. The tab is read-only for everyone.
 */

// Section headings
export const SUMMARY_HEADING = 'Summary'
export const TASKS_HEADING = 'Tickets'
export const USAGE_HEADING = 'Usage'
export const RECENT_HEADING = 'Recent activity'
export const REPORTS_HEADING = 'Reports'
export const ASKS_HEADING = 'Asks'

// Summary, Tasks and Usage (the performance read)
export const SUCCESS_RATE = 'Success rate'
export const TASKS_DONE = 'Tickets done'
export const AVERAGE_RESPONSE = 'Average response'
export const COMPLETED = 'Completed'
export const FAILED = 'Failed'
export const TOTAL_TOKENS = 'Total tokens used'
export const TOTAL_COST = 'Total cost'
export const AVERAGE_TOKENS = 'Avg tokens per ticket'
export const TOTAL_REQUESTS = 'Total requests'
export const PERFORMANCE_FAILED = "This agent's numbers did not load."
export const NO_VALUE = '—'

// Recent activity (the run feed)
// US-306 (D24): chats this agent answered in come back too; a chat from before that record is not listed.
export const RECENT_CAPTION = 'Chats it answered, routines, Playbook runs and tickets from the last 30 days.'
export const RECENT_EMPTY = 'No chats, routines, Playbook runs or tickets in the last 30 days.'
export const RECENT_FAILED = 'Recent activity did not load.'
export const FEED_TYPE_LABELS: Readonly<Record<string, string>> = Object.freeze({
  routine: 'Routine',
  recipe: 'Playbook',
  task: 'Ticket',
  mission: 'Mission',
  chat: 'Chat',
})
export const FEED_STATUS_LABELS: Readonly<Record<string, string>> = Object.freeze({
  completed: 'Completed',
  failed: 'Failed',
  running: 'Running',
  pending: 'Pending',
  cancelled: 'Cancelled',
  paused: 'Paused',
})

// Reports
export function reportsCaption(latest: number): string {
  return `Last 30 days. OK, Attention, the grade and Ungraded count the latest ${latest}.`
}
export const REPORTS_TOTAL = 'Reports'
export const REPORTS_OK = 'OK'
export const REPORTS_ATTENTION = 'Attention'
export const REPORTS_AVERAGE_GRADE = 'Average grade'
export const REPORTS_UNGRADED = 'Ungraded'
export const REPORTS_EMPTY = 'No reports yet. They appear when this agent runs a heartbeat or delivers one.'
export const REPORTS_FAILED = "This agent's reports did not load."
export const UNGRADED_MARK = '—'

export function gradeOutOfFive(grade: number): string {
  return `${grade}/5`
}

// Asks (D17)
export const ASKS_CAPTION = 'What this agent asked other agents, and what they asked it, in the rooms you are in.'
export const ASKS_EMPTY = 'No asks yet'
export const ASKS_FAILED = "This agent's asks did not load."
export const ASKED = 'Asked'
export const ASKED_BY = 'Asked by'
export const IN_ROOM = 'in'

// Shared
export const RETRY = 'Retry'
export const SHOW_MORE = 'Show more'
export const LOADING = 'Loading…'
