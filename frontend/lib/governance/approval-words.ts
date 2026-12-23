/**
 * PRD-315 7.1, 7.3 (D3): what every approval says, in one place. A tool is named by what it does ("Update a ticket"),
 * never by its raw name; a risk nobody set is left out, never shown as "unknown"; and what a person decided reads
 * "Approved" or "Rejected", whatever the store calls it. The store's own values (`granted`, `denied`) are unchanged:
 * they are read here and nowhere shown.
 */
import { toolWords } from '@/lib/chat/tool-words'

/** The two answers, on every button that decides something. */
export const APPROVE = 'Approve'
export const REJECT = 'Reject'

/** A connected app's action named with the wrapper in front ("composio_gmail_send"); the wrapper itself is left alone. */
const APP_ACTION = /^composio_(?!execute$)/i
/** What the server answers for an action no rule put a risk on. */
const RISK_NOT_SET: ReadonlySet<string> = new Set(['', 'unknown'])

type Params = Readonly<Record<string, unknown>>

function paramsOf(value: unknown): Params {
  return value !== null && typeof value === 'object' && !Array.isArray(value) ? (value as Params) : {}
}

/** What the tool would do, in words: "Update a ticket", "Gmail: send the email". `params` names a wrapper's action. */
export function approvalToolWords(toolName: string, params?: unknown): string {
  const own = APP_ACTION.test(toolName) ? toolName.replace(APP_ACTION, '').toUpperCase() : toolName
  return toolWords({ toolName: own, input: paramsOf(params), state: 'running', waiting: true })
}

/** The risk as it was set, or null when nobody set one. */
export function knownRisk(riskClass: string | null | undefined): string | null {
  const risk = (riskClass ?? '').trim()
  return RISK_NOT_SET.has(risk.toLowerCase()) ? null : risk
}

/** The oversight fields a chat card carries (PRD-181 S5). */
interface CardRisk {
  readonly risk_tier?: string
  readonly risk_class?: string
  readonly oversight_rationale?: string
}

/** Whether a chat card has a risk to show: one nobody set arrives as "unknown", with a sentence about that. */
export function cardShowsRisk({ risk_tier, risk_class, oversight_rationale }: CardRisk): boolean {
  if (risk_class !== undefined && knownRisk(risk_class) === null) return false
  return Boolean(risk_tier || oversight_rationale)
}

const STATUS_WORDS: Readonly<Record<string, string>> = Object.freeze({
  pending: 'Waiting', granted: 'Approved', denied: 'Rejected', revoked: 'Revoked', expired: 'Expired',
})
/** The store keeps an answered question as granted and a dismissed one as denied. */
const QUESTION_STATUS_WORDS: Readonly<Record<string, string>> = Object.freeze({
  ...STATUS_WORDS, granted: 'Answered', denied: 'Dismissed',
})

/** A decision's word: "Approved", never "granted". A status this list does not know reads as the server sent it. */
export function statusWord(status: string, kind?: string | null): string {
  const words = kind === 'question' ? QUESTION_STATUS_WORDS : STATUS_WORDS
  return words[status] ?? status.replace(/_/g, ' ')
}
