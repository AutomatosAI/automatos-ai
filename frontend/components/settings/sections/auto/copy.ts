/**
 * PRD-293 US-404 — the words of Settings → Auto, in one place. The option lists and the thinking dial's notes
 * are the ones the orchestrator settings already hold (`components/settings/orchestrator-settings-config.ts`);
 * a refusal's sentence is the server's, never one of these.
 */
import type { CapBounds, CapName } from '@/lib/proactive/settings'

/** One sentence after "Nothing was changed." on the failed card. */
export const FAILED_DETAIL = 'Auto keeps working with the settings it already has.'

/** A reader's line on every row (PRD §4.10). */
export const WHO_CAN_CHANGE = 'A workspace owner or admin can change this.'

/** The two parts of the section's draft, as the Save bar names them when one fails ("… was not saved"). */
export const AUTO_PART_LABEL = 'The change to Auto'
export const CAPS_PART_LABEL = 'The change to the limits'

export interface AutoCardWords {
  readonly id: AutoCardId
  readonly title: string
  readonly description: string
}

export type AutoCardId = 'model' | 'thinking' | 'personality' | 'acting' | 'heartbeat' | 'review'

/** The cards of the main column under "What Auto depends on", in order; each is an area of the draft. */
export const AUTO_CARDS: readonly AutoCardWords[] = [
  { id: 'model', title: 'Model', description: "The model Auto thinks with. Reset returns it to this install's default model." },
  { id: 'thinking', title: 'Thinking', description: 'How hard Auto reasons before it answers.' },
  { id: 'personality', title: 'Personality', description: 'How Auto writes and behaves, and where it asks you to decide.' },
  { id: 'acting', title: 'Acting on its own', description: "When it's on, Auto checks in on the workspace's work in the background and suggests what needs doing. A suggestion never runs by itself: someone presses Start." },
  { id: 'heartbeat', title: 'Heartbeat', description: 'A regular check on your agents and tickets. A saved change applies within about a minute.' },
  { id: 'review', title: 'Weekly review', description: 'A weekly review of your agents, from their real tickets and runs.' },
]

export function cardWords(id: AutoCardId): AutoCardWords {
  return AUTO_CARDS.find((card) => card.id === id) ?? AUTO_CARDS[0]
}

/** Each row's label, by its path in the read; the confirm of "Reset this section" lists them. */
const ROW_LABELS: Readonly<Record<string, string>> = {
  'llm.model_id': 'Model',
  'dashboards_model.model_id': 'Model for dashboards',
  'llm.temperature': 'Temperature',
  'llm.max_tokens': 'Max output tokens',
  thinking_level: 'Effort',
  personality_mode: 'Personality mode',
  custom_soul: 'Custom soul prompt',
  communication_style: 'Communication style',
  proactive_level: 'When the heartbeat finds something',
  preferred_channel: 'Channel for approvals',
  'heartbeat.enabled': 'Heartbeat',
  'heartbeat.interval_minutes': 'Interval',
  'heartbeat.active_hours_start': 'Active from',
  'heartbeat.active_hours_end': 'Active until',
  'heartbeat.timezone': 'Time zone',
  'heartbeat.checklist': 'Checklist',
  'harness.mode': 'Mode',
}

export function rowLabel(path: string): string {
  return ROW_LABELS[path] ?? path
}

/** The rows' help lines. */
export const HELP = {
  model: "This workspace's Auto. While it follows the install's default, the field says so.",
  dashboardsModel: 'Used for what you ask on the Dashboards page. Each call is charged on the model that answers.',
  temperature: 'How varied Auto’s answers are. 0 gives the same answer each time; 2 the most varied.',
  maxTokens: 'The longest answer Auto may write.',
  personality: 'The voice Auto writes in.',
  customSoul: 'Markdown is supported. It replaces the default personality and is read on every turn.',
  communication: 'Concise keeps to the answer. Detailed explains its reasons.',
  proactive: 'What Auto does when its heartbeat finds something.',
  channel: 'Where Auto sends approval requests, decision asks and urgent escalations. A ticket is always created on the board as a backup record.',
  heartbeat: 'Auto wakes up on a schedule to check on your agents and tickets.',
  interval: 'How long between checks.',
  activeFrom: 'Auto does not check before this time.',
  activeUntil: 'Auto does not check after this time.',
  timezone: 'An IANA time zone, such as Europe/Lisbon.',
  checklist: 'What Auto checks each time. One item per line.',
} as const

/** PRD-300: the model for dashboards. With none chosen, what is asked on the Dashboards page runs on Auto's model. */
export const DASHBOARDS_MODEL_LABEL = 'Model for dashboards'
export const SAME_AS_AUTO = 'Same as Auto'

const TOKENS = 'tokens'
export const TO = 'to'

export function tokensLine(count: number): string {
  return `${count} ${TOKENS}`
}

/** "~120 tokens": a rough size of the custom soul, four characters a token. */
export function soulSizeLine(text: string): string {
  const CHARS_PER_TOKEN = 4
  return `~${Math.ceil(text.length / CHARS_PER_TOKEN)} ${TOKENS}`
}

export const SOUL_PLACEHOLDER = "Describe Auto's personality, tone and behaviour."
export const CHECKLIST_PLACEHOLDER = "- Check agent health status\n- Review pending tickets\n- Summarize today's activity"
export const TIMEZONE_PLACEHOLDER = 'Europe/Lisbon'

/** The channel options besides the connected channels. */
export const IN_APP_CHANNEL = { value: 'in_app', label: 'In-app notification' } as const
export const WEBHOOK_CHANNEL = { value: 'webhook', label: 'Webhook URL' } as const

/** A platform's name as a channel option: "telegram" reads "Telegram". */
export function platformLabel(platform: string): string {
  return platform.charAt(0).toUpperCase() + platform.slice(1)
}

/** The heartbeat's intervals, the ones the save route takes. */
export const INTERVALS: readonly { readonly value: number; readonly label: string }[] = [
  { value: 15, label: 'Every 15 minutes' },
  { value: 30, label: 'Every 30 minutes' },
  { value: 60, label: 'Every hour' },
  { value: 120, label: 'Every 2 hours' },
  { value: 240, label: 'Every 4 hours' },
  { value: 480, label: 'Every 8 hours' },
  { value: 1440, label: 'Daily' },
  { value: 10080, label: 'Weekly' },
]

export function intervalLabel(minutes: number): string {
  return INTERVALS.find((option) => option.value === minutes)?.label ?? `Every ${minutes} minutes`
}

/** In place of the heartbeat's other rows while it is off. */
export const HEARTBEAT_OFF_LINE = 'Its interval, active hours, time zone and checklist are set here while the heartbeat is on.'

/** D19, D31: where the heartbeat's reports go, with a link to Notifications. */
export const REPORTS_LABEL = 'Reports'
export const REPORTS_LEAD = 'Heartbeat reports go where'
export const REPORTS_LINK = 'Notifications'
export const REPORTS_TAIL = 'sends “Heartbeat complete”.'

/** Acting on its own (PRD-268 §6.9). */
export const WORKSPACE_SWITCH_LABEL = 'Proactive Auto for this workspace'
export const WORKSPACE_SWITCH_HELP = 'Off means Auto only answers when someone writes to it.'
export const LOADING = 'Loading…'
export const READ_AGAIN = 'Retry'
export const RESET_CAPS = 'Put the limits back to their defaults'
export const CAPS_INTRO = 'Each limit can be made stricter than its default, never looser.'

/** What Auto is doing here, from the workspace's `effective_mode`. */
export const MODE_LINES = Object.freeze({
  live: 'Auto is checking in and suggesting.',
  shadow: 'Auto is checking in quietly: suggestions are recorded, but nothing is sent yet.',
  offButSwitchedOn: "Switched on here, but Proactive Auto isn't running on this server yet.",
})

interface CapCopy {
  readonly label: string
  readonly note?: string
}

export const CAP_COPY: Readonly<Record<CapName, CapCopy>> = {
  max_model_runs_per_day: {
    label: 'Check-ins that reach the model, per day',
    note: "A check-in that finds nothing new doesn't count.",
  },
  max_suggestions_per_run: { label: 'Suggestions per check-in' },
  max_new_per_person_per_day: { label: 'New suggestions per person, per day' },
  max_open_per_person: { label: 'Open suggestions per person', note: 'Past this, their oldest open suggestions expire.' },
  max_open_per_agent: { label: 'Open suggestions per agent' },
  min_interval_minutes: { label: "Shortest gap between an agent's check-ins, in minutes" },
  max_interval_minutes: {
    label: "Longest gap between an agent's check-ins, in minutes",
    note: "A failing agent's check-ins slow down to this, at most.",
  },
}

/** "From 0 to 48." */
export function rangeLine({ min, max }: CapBounds): string {
  return `From ${min} to ${max}.`
}

/** "Enter a whole number from 0 to 48." */
export function outOfRangeLine({ min, max }: CapBounds): string {
  return `Enter a whole number from ${min} to ${max}.`
}

/** A cap that does not fit, as the Save bar says it. */
export function capRefusal(label: string, bounds: CapBounds): string {
  return `${label}: ${outOfRangeLine(bounds)}`
}

/** The closed card's line for acting on its own. */
export function actingSummary(enabled: boolean, minMinutes: number, maxMinutes: number, runs: number): string {
  if (!enabled) return 'Off'
  return `On · Every ${minMinutes} to ${maxMinutes} minutes · ${runs} model runs a day`
}

/** The side column (PRD §4.5): read once or done once; nothing here takes part in Save. */
export const LAST_HEARTBEAT = 'Last heartbeat'
export const RUN_NOW = 'Run now'
export const RUNNING = 'Running…'
export const RUN_NOW_FAILED = 'The heartbeat did not run. Try again in a moment.'
export const RUN_NEEDS_SWITCH = 'Switch the heartbeat on to run it.'
export const NO_HEARTBEAT_YET = 'No heartbeat has run yet.'
export const HEARTBEAT_NOT_READ = 'The last heartbeat could not be read.'
export const NO_DETAILS = 'No details available.'
export const PASSED = 'Passed'
export const DID_NOT_PASS = 'Did not pass'

export function tokensUsedLine(count: number): string {
  return `${count} tokens used`
}

export const LAST_REVIEW = 'Last weekly review'
export const NO_REVIEW_YET = 'No weekly review yet.'
export const REVIEW_NOT_READ = 'When the last review ran could not be read.'
export const OPEN_THE_REVIEW = 'Open the review'

/** Reset this section (PRD §4.11): the dashed block and its confirm. */
export const RESET_SECTION = 'Reset this section'
export const RESET_SECTION_LINE = 'Every changed setting on Auto goes back to its default. You are asked first.'
export const NOTHING_TO_RESET = 'Every setting is at its default.'

export function resetIntro(count: number): string {
  return count === 1 ? '1 setting goes back to its default:' : `${count} settings go back to their defaults:`
}

export const RESET_CONFIRM = {
  title: 'Reset Auto to its defaults?',
  note: 'This takes effect at once and cannot be undone.',
  tickLabel: 'I understand that these settings go back to their defaults.',
  confirmLabel: 'Reset',
} as const

/** The language and form a date is written in. */
const DATE_LOCALE = 'en-GB'
const DAY_FORMAT: Intl.DateTimeFormatOptions = { weekday: 'long', day: 'numeric', month: 'long' }
const MOMENT_FORMAT: Intl.DateTimeFormatOptions = { ...DAY_FORMAT, hour: '2-digit', minute: '2-digit' }

function formatted(at: string, format: Intl.DateTimeFormatOptions): string | null {
  const moment = new Date(at)
  return Number.isNaN(moment.getTime()) ? null : new Intl.DateTimeFormat(DATE_LOCALE, format).format(moment)
}

/** "Monday 30 November." */
export function reviewDayLine(at: string): string | null {
  const day = formatted(at, DAY_FORMAT)
  return day ? `${day}.` : null
}

/** "Monday 30 November, 14:30". */
export function momentLine(at: string): string | null {
  return formatted(at, MOMENT_FORMAT)
}
