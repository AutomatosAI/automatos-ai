/**
 * PRD-293 US-409 — a site's two forms as pure functions: what is saved (as read, with the defaults a site that
 * never saved one starts from), what was changed, and what is sent. `PATCH /api/sites/{id}/settings` merges the
 * top-level keys it is sent, so each form sends its own key only (`cart_idle` or `callback`), whole, as read
 * with the changed fields set.
 */
import type {
  CallbackDestination, CallbackPlatform, CallbackSettings, CartIdleSettings, Site,
} from '@/lib/sites/types'

export const IDLE_MIN = 10
export const IDLE_MAX = 600

const CART_IDLE_DEFAULTS: CartIdleSettings = {
  enabled: false,
  idle_seconds: 90,
  greeting: 'Any questions before you check out?',
  frequency_cap: { scope: 'session', max_pops: 1 },
}

/** The chat platforms a callback can be sent to; a webhook is the fourth choice. */
export const CHAT_PLATFORMS = ['telegram', 'slack', 'whatsapp'] as const
const PLATFORMS: readonly string[] = [...CHAT_PLATFORMS, 'webhook']

export type DestinationChoice = CallbackPlatform | 'off'

/** The fields of cart-idle the form edits; the switch saves at once. */
export interface CartIdleEdits {
  readonly idle_seconds?: number
  readonly greeting?: string
}

export function cartIdleOf(site: Site): CartIdleSettings {
  return { ...CART_IDLE_DEFAULTS, ...(site.settings.cart_idle ?? {}) }
}

export function cartIdleToSave(site: Site, edits: CartIdleEdits): CartIdleSettings {
  return { ...cartIdleOf(site), ...edits }
}

/** The edits after one field changed: a field put back to its saved value is no change. */
export function withCartIdleEdit(site: Site, edits: CartIdleEdits, patch: CartIdleEdits): CartIdleEdits {
  const saved = cartIdleOf(site)
  const next = { ...edits, ...patch }
  return Object.fromEntries(
    Object.entries(next).filter(([field, value]) => saved[field as keyof CartIdleEdits] !== value),
  ) as CartIdleEdits
}

export function idleInRange(seconds: number): boolean {
  return seconds >= IDLE_MIN && seconds <= IDLE_MAX
}

export function greetingGiven(greeting: string): boolean {
  return greeting.trim().length > 0
}

function destinationOf(raw: unknown): CallbackDestination | null {
  if (!raw || typeof raw !== 'object') return null
  const { platform, channel_id, chat_id, webhook_url } = raw as Partial<CallbackDestination>
  if (typeof platform !== 'string' || !PLATFORMS.includes(platform)) return null
  return { platform, channel_id, chat_id, webhook_url }
}

/**
 * The saved callback, as the form shows it: one destination. More may be stored (the dispatcher fans out);
 * the first valid one is shown and saved.
 */
export function callbackOf(site: Site): CallbackSettings {
  const stored = site.settings.callback
  const raw: unknown = stored?.destinations
  const first = Array.isArray(raw) ? raw.map(destinationOf).find((dest) => dest !== null) ?? null : null
  return { enabled: stored?.enabled ?? false, destinations: first ? [first] : [] }
}

export function choiceOf(destinations: readonly CallbackDestination[]): DestinationChoice {
  return destinations[0]?.platform ?? 'off'
}

/** The destinations after a new choice; the same platform keeps what was typed for it. */
export function destinationsFor(choice: DestinationChoice, current: readonly CallbackDestination[]): CallbackDestination[] {
  if (choice === 'off') return []
  const kept = current[0]?.platform === choice ? current[0] : null
  return [{ platform: choice, channel_id: kept?.channel_id, chat_id: kept?.chat_id, webhook_url: kept?.webhook_url }]
}

export function withDestinationPatch(
  current: readonly CallbackDestination[], patch: Partial<CallbackDestination>,
): CallbackDestination[] {
  return current[0] ? [{ ...current[0], ...patch }] : []
}

export function sameDestinations(a: readonly CallbackDestination[], b: readonly CallbackDestination[]): boolean {
  return JSON.stringify(a) === JSON.stringify(b)
}

/** A webhook needs an http(s) address; a chat platform is checked by the server against the workspace's channels. */
export function webhookGiven(destinations: readonly CallbackDestination[]): boolean {
  const dest = destinations[0]
  if (!dest || dest.platform !== 'webhook') return true
  const url = dest.webhook_url?.trim() ?? ''
  return url.startsWith('http://') || url.startsWith('https://')
}
