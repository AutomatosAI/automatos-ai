/**
 * PRD-293 US-113 (D16) — the data layer of Settings → Notifications: the server's list of events, in groups, and
 * where each can go (GET /api/notification-preferences/events), read against the person's stored rows (GET
 * /api/notification-preferences).
 *
 * - `notificationEventsOf` checks the read at the boundary and fails with a sentence when its shape is wrong. Each
 *   event says whose choice it is (`scope`), and the read says whether the caller may change the workspace's.
 * - `rowStateOf` says what one event does today: not set (no row: the dispatcher rings the bell), where it goes, and
 *   whether that destination is delivering (an outside one with no connected channel is not: the bell gets it).
 * - `rowsForChange` is the PUT for one changed event. The PUT replaces every row the caller has for that event, so
 *   the event's push rows (the phone's switches) go back with it unchanged.
 * - The section's draft: `withEdit` keeps the person's unsaved choices (a choice that puts back what is saved is no
 *   change), `shownStateOf` lays one over the saved state, `rowsToSave` is the one PUT for every changed event, and
 *   `prefsAfterSave` is the stored rows once it is made.
 *
 * Pure: no React, no network.
 */
import type { PreferenceRow } from '@/hooks/use-notifications-api'

/**
 * Whose choice an event's destination is: `workspace` (raised for the whole workspace, set by an owner or admin) or
 * `person` (raised to one person, each sets their own).
 */
export type EventScope = 'workspace' | 'person'

export interface NotificationEvent {
  readonly event_type: string
  readonly label: string
  readonly description: string
  readonly scope: EventScope
}

export interface NotificationEventGroup {
  readonly id: string
  readonly label: string
  readonly events: readonly NotificationEvent[]
}

export interface NotificationDestination {
  readonly value: string
  readonly label: string
  /** Sent through a channel the workspace connects (Telegram, Slack, webhook). */
  readonly outside: boolean
  /** False when an outside destination has no connected channel. */
  readonly connected: boolean
}

export interface NotificationEvents {
  readonly groups: readonly NotificationEventGroup[]
  readonly destinations: readonly NotificationDestination[]
  /** Whether the caller may change where a workspace event goes (an owner or admin). */
  readonly can_change_workspace: boolean
}

export interface RowState {
  /** False when the person (and the workspace) stored nothing for the event: it goes to the bell. */
  readonly chosen: boolean
  readonly destination: string
  readonly enabled: boolean
  /** The outside destination that cannot deliver, when the chosen one is such; else null. */
  readonly notDelivering: NotificationDestination | null
  /** The other destinations a stored row also sends it to. */
  readonly alsoTo: readonly string[]
}

export interface RowChange {
  readonly destination: string
  readonly enabled: boolean
}

const PUSH = 'push'
const IN_APP = 'in_app'
const SILENT = 'silent'
const SHAPE_ERROR = 'The notification events came back in a shape Settings cannot read.'

type Fields = Readonly<Record<string, unknown>>

function fieldsOf(value: unknown): Fields {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) throw new Error(SHAPE_ERROR)
  return value as Fields
}

function textOf(value: unknown): string {
  if (typeof value !== 'string') throw new Error(SHAPE_ERROR)
  return value
}

function listOf(value: unknown): readonly unknown[] {
  if (!Array.isArray(value)) throw new Error(SHAPE_ERROR)
  return value
}

const SCOPES: readonly EventScope[] = ['workspace', 'person']

function scopeOf(value: unknown): EventScope {
  const scope = SCOPES.find((known) => known === value)
  if (scope === undefined) throw new Error(SHAPE_ERROR)
  return scope
}

function eventOf(value: unknown): NotificationEvent {
  const fields = fieldsOf(value)
  return {
    event_type: textOf(fields.event_type),
    label: textOf(fields.label),
    description: textOf(fields.description),
    scope: scopeOf(fields.scope),
  }
}

function groupOf(value: unknown): NotificationEventGroup {
  const fields = fieldsOf(value)
  return { id: textOf(fields.id), label: textOf(fields.label), events: listOf(fields.events).map(eventOf) }
}

function destinationOf(value: unknown): NotificationDestination {
  const fields = fieldsOf(value)
  if (typeof fields.outside !== 'boolean' || typeof fields.connected !== 'boolean') throw new Error(SHAPE_ERROR)
  return { value: textOf(fields.value), label: textOf(fields.label), outside: fields.outside, connected: fields.connected }
}

/** GET /api/notification-preferences/events, checked. */
export function notificationEventsOf(body: unknown): NotificationEvents {
  const fields = fieldsOf(body)
  if (typeof fields.can_change_workspace !== 'boolean') throw new Error(SHAPE_ERROR)
  return {
    groups: listOf(fields.groups).map(groupOf),
    destinations: listOf(fields.destinations).map(destinationOf),
    can_change_workspace: fields.can_change_workspace,
  }
}

/** The stored rows for one event that say where it is delivered (a push row is the phone's switch, never one). */
function deliveryRowsOf(prefs: readonly PreferenceRow[], eventType: string): readonly PreferenceRow[] {
  return prefs.filter((row) => row.event_type === eventType && row.destination !== PUSH)
}

function liveDestination(row: PreferenceRow): string | null {
  return row.enabled && row.destination !== SILENT ? row.destination : null
}

/** The outside destination a switched-on choice names when it has no connected channel; else null. */
function notDeliveringOf(
  destination: string,
  enabled: boolean,
  destinations: readonly NotificationDestination[],
): NotificationDestination | null {
  const chosen = destinations.find((d) => d.value === destination)
  return enabled && chosen !== undefined && chosen.outside && !chosen.connected ? chosen : null
}

/** What one event does today, from the person's stored rows and the destinations the server can deliver to. */
export function rowStateOf(
  eventType: string,
  prefs: readonly PreferenceRow[],
  destinations: readonly NotificationDestination[],
): RowState {
  const [first, ...rest] = deliveryRowsOf(prefs, eventType)
  if (first === undefined) {
    return { chosen: false, destination: IN_APP, enabled: true, notDelivering: null, alsoTo: [] }
  }
  const alsoTo = rest.map(liveDestination).filter((d): d is string => d !== null && d !== first.destination)
  return {
    chosen: true,
    destination: first.destination,
    enabled: first.enabled,
    notDelivering: notDeliveringOf(first.destination, first.enabled, destinations),
    alsoTo,
  }
}

/** The PUT body's rows for one changed event: its push rows as they are, and the one row chosen. */
export function rowsForChange(prefs: readonly PreferenceRow[], eventType: string, change: RowChange): PreferenceRow[] {
  const pushRows = prefs.filter((row) => row.event_type === eventType && row.destination === PUSH)
  return [
    ...pushRows.map((row) => ({ ...row })),
    { event_type: eventType, destination: change.destination, enabled: change.enabled, channel_connection_id: null },
  ]
}

/** The person's unsaved choices, by event type. */
export type RowEdits = Readonly<Record<string, RowChange>>

export const NO_EDITS: RowEdits = Object.freeze({})

/** The edits with one event's choice set; a choice that puts back what is saved drops the event's edit. */
export function withEdit(edits: RowEdits, eventType: string, change: RowChange, saved: RowState): RowEdits {
  const rest: RowEdits = Object.fromEntries(Object.entries(edits).filter(([key]) => key !== eventType))
  const same = saved.destination === change.destination && saved.enabled === change.enabled
  return same ? rest : { ...rest, [eventType]: change }
}

/** What an event shows: its saved state, or the person's unsaved choice in its place. */
export function shownStateOf(
  saved: RowState,
  edit: RowChange | undefined,
  destinations: readonly NotificationDestination[],
): RowState {
  if (edit === undefined) return saved
  return {
    chosen: true,
    destination: edit.destination,
    enabled: edit.enabled,
    notDelivering: notDeliveringOf(edit.destination, edit.enabled, destinations),
    alsoTo: [],
  }
}

/** The one PUT for every changed event: each event's push rows as they are, and its one row chosen. */
export function rowsToSave(prefs: readonly PreferenceRow[], edits: RowEdits): PreferenceRow[] {
  return Object.entries(edits).flatMap(([eventType, change]) => rowsForChange(prefs, eventType, change))
}

/** The stored rows once a PUT is made: every event it named holds the rows sent, the others as they were. */
export function prefsAfterSave(prefs: readonly PreferenceRow[], sent: readonly PreferenceRow[]): PreferenceRow[] {
  const named = new Set(sent.map((row) => row.event_type))
  return [...prefs.filter((row) => !named.has(row.event_type)), ...sent.map((row) => ({ ...row }))]
}

/** The ids of the groups holding an unsaved choice, in the server's order. */
export function changedGroupIds(groups: readonly NotificationEventGroup[], edits: RowEdits): string[] {
  return groups
    .filter((group) => group.events.some((event) => event.event_type in edits))
    .map((group) => group.id)
}

/** Whether the person may only read this event: one for the whole workspace, and they are not an owner or admin. */
export function isLockedFor(event: NotificationEvent, canChangeWorkspace: boolean): boolean {
  return event.scope === 'workspace' && !canChangeWorkspace
}

/** The label the server gives a destination; its value when the server names no such destination. */
export function destinationLabelOf(destinations: readonly NotificationDestination[], value: string): string {
  return destinations.find((d) => d.value === value)?.label ?? value
}
