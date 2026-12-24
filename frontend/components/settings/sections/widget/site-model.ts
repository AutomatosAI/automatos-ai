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

/** The platform a stored destination names (any case, as the server reads it), or null when it is none we send to. */
function platformOf(raw: unknown): CallbackPlatform | null {
  const named = raw && typeof raw === 'object' ? (raw as { platform?: unknown }).platform : null
  const platform = typeof named === 'string' ? named.trim().toLowerCase() : ''
  return PLATFORMS.includes(platform) ? (platform as CallbackPlatform) : null
}

/** The stored destinations a request can reach, as stored. One that names no platform is delivered nowhere and is left out. */
function storedDestinations(site: Site): readonly CallbackDestination[] {
  const raw: unknown = site.settings.callback?.destinations
  return Array.isArray(raw) ? raw.filter((dest) => platformOf(dest) !== null) : []
}

function shownDestination(stored: CallbackDestination): CallbackDestination {
  const { channel_id, chat_id, webhook_url } = stored
  return { platform: platformOf(stored) ?? stored.platform, channel_id, chat_id, webhook_url }
}

/** The saved callback, as the form shows it: one destination, the first. More may be stored (the dispatcher fans out). */
export function callbackOf(site: Site): CallbackSettings {
  return {
    enabled: site.settings.callback?.enabled ?? false,
    destinations: storedDestinations(site).slice(0, 1).map(shownDestination),
  }
}

/** What the callback form changes: the switch, or the destination it shows (none for "Off"). */
export interface CallbackChange {
  readonly enabled?: boolean
  readonly destinations?: readonly CallbackDestination[]
}

/** The stored destinations with the shown one changed; the others stay. "Off" takes them all out. */
function changedDestinations(site: Site, [edited]: readonly CallbackDestination[]): CallbackDestination[] {
  if (!edited) return []
  const [first, ...others] = storedDestinations(site)
  const samePlatform = first !== undefined && platformOf(first) === edited.platform
  return [samePlatform ? { ...first, ...edited } : edited, ...others]
}

/**
 * The whole callback block to send, as stored with the change set: the server replaces the block, so what this form
 * does not show (the promised hours, the working hours, the hourly limit, further destinations) is sent back as read.
 */
export function callbackToSave(site: Site, { enabled, destinations }: CallbackChange): CallbackSettings {
  return {
    ...site.settings.callback,
    enabled: enabled ?? callbackOf(site).enabled,
    destinations: destinations ? changedDestinations(site, destinations) : [...storedDestinations(site)],
  }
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
