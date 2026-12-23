/**
 * PRD-293 US-410, D24, D27, D29 — the words of Settings → Limits, and the three rows it draws. A request limit
 * or the daily spend limit that nobody has set is "no limit": said in words, never drawn as a zero.
 */

export const LIMITS_CATEGORY = 'api_rate_limiting'
export const SPEND_CATEGORY = 'llm_cost_audit'

/** The lowest value a request limit takes: the server refuses less, with its own sentence. */
export const MIN_REQUESTS_PER_MINUTE = 30

/** How a row's value is written and compared: a whole number, an amount of money, or a pick from a list. */
export type RowKind = 'whole' | 'money' | 'level'

/**
 * What a row means while nobody has set it here (the server's rule, api/system_settings.py and the limit checks):
 * - `no-limit`: no limit applies (the daily spend limit);
 * - `policy-plane`: no limit applies while the policy plane is off; while it is on, the default or the
 *   environment's value applies (requests a minute, per address);
 * - `applies`: the value in force always applies, the default or the environment's (a server key's ceiling).
 */
export type WhenUnset = 'no-limit' | 'policy-plane' | 'applies'

/** How the edits of a row read and compare it. */
export interface RowRule {
  readonly kind: RowKind
  /** The row's value applies while it is not set here: it is shown, never "no limit". */
  readonly appliesUnset?: boolean
}

export interface LimitSpec {
  readonly category: string
  readonly key: string
  readonly kind: RowKind
  readonly whenUnset: WhenUnset
  readonly label: string
  readonly help: string
  /** After the input: "a minute", "a day". */
  readonly unit: string
  readonly testId: string
}

export const SPEND_SPEC: LimitSpec = {
  category: SPEND_CATEGORY, key: 'spend_ceiling_usd', kind: 'money', whenUnset: 'no-limit', label: 'Daily spend limit',
  unit: 'a day',
  help: 'The most this install may spend on models in one day. No limit applies until you set one. '
    + 'To remove it again, use Reset.',
  testId: 'limit-row-spend',
}

export const REQUESTS_SPEC: LimitSpec = {
  category: LIMITS_CATEGORY, key: 'requests_per_minute', kind: 'whole', whenUnset: 'policy-plane',
  label: 'Requests a minute', unit: 'a minute',
  help: `How many requests one address may make each minute, on every route. At least ${MIN_REQUESTS_PER_MINUTE}.`,
  testId: 'limit-row-requests',
}

export const SERVER_KEY_SPEC: LimitSpec = {
  category: LIMITS_CATEGORY, key: 'server_key_requests_per_minute', kind: 'whole', whenUnset: 'applies',
  unit: 'a minute',
  label: 'Requests a minute for one server key',
  help: 'How many requests any one server key may make each minute. A key’s own limit can only be lower. '
    + `At least ${MIN_REQUESTS_PER_MINUTE}.`,
  testId: 'limit-row-server-key',
}

/** The rows of the card, in the order the frame draws them. */
export const LIMIT_SPECS: readonly LimitSpec[] = [SPEND_SPEC, REQUESTS_SPEC, SERVER_KEY_SPEC]

export const LIMITS_CARD_TITLE = 'Install limits'
export const LIMITS_CARD_LINE = 'What this install may spend and how fast it may be called.'
export const LIMITS_PART_LABEL = 'Install limits'

/** A row nobody has set (D27, D29): said in words, in the input's place when read-only. */
export const NO_LIMIT = 'No limit'
export const NOT_SET_LINE = 'Not set. No limit applies.'
export const ENVIRONMENT_TAKEOVER_LINE = 'Saving a value here takes over from the environment.'
/** Under a row a person emptied: an empty box is never saved. */
export const CLEARED_USE_RESET = 'An empty box is not saved, so this limit stays. To remove it, use Reset.'
export const CLEARED_KEPT = 'An empty box is not saved, so the limit in force stays.'

/**
 * Under a per-address limit nobody set here, when the row carries no sentence of the server's: no limit applies
 * unless the policy plane enforces, and then the value in force does.
 */
export function policyPlaneLine(inForce: string | null, fromEnvironment: boolean): string {
  const source = fromEnvironment ? 'the environment’s value' : 'the default'
  const value = inForce ? `${source}, ${inForce} a minute,` : source
  return `Not set here. No limit applies, unless the policy plane enforces: then ${value} applies.`
}
export const SPEND_PREFIX = '$'

/** What keeps working while the section could not be read. */
export const FAILED_DETAIL = 'Every limit in force stays as it is.'

// The spend bar
export const USED_TODAY = 'Used today'
export const SPEND_BAR_NAME = 'Spend used today'
export const SPEND_UNREADABLE = 'Today’s spend could not be read. The limit above is not affected.'
export const SPEND_READING = 'Reading today’s spend…'
export const WHEN_REACHED_LEAD = 'When the limit is reached:'
export const WHEN_REACHED =
  'Auto stops starting new work until the next spend day. Work already running is not stopped.'

export function dollars(amount: number): string {
  return `$${amount.toFixed(2)}`
}

/** "$13.40 of $20.00 · 67%" */
export function usedOfLimit(spent: number, limit: number, percent: number): string {
  return `${dollars(spent)} of ${dollars(limit)} · ${percent}%`
}

/** "$13.40. No limit is set." */
export function usedWithoutLimit(spent: number): string {
  return `${dollars(spent)}. No limit is set.`
}

// The side column
export const SOURCES_TITLE = 'Where a value comes from'
export const SOURCE_LINES: readonly { readonly id: string; readonly chip: string; readonly line: string }[] = [
  { id: 'default', chip: 'Default', line: 'Nobody has set it. Automatos chose the value.' },
  { id: 'here', chip: 'Set here', line: 'Saved on this page. Reset goes back to the environment’s value, or the default.' },
  { id: 'environment', chip: 'Set by the environment', line: 'Comes from the install’s environment. Saving a value here takes over, and the row then reads Set here.' },
]
