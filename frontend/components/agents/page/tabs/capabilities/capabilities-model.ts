/**
 * PRD-291 §4.3 — the Capabilities tab's reads as typed rows, and the switch arithmetic, as pure functions.
 *
 * Keys, read from the routes (not assumed): `GET /api/workspaces/{ws}/plugins` and `GET /api/agents/{id}/plugins`
 * both key a plugin by `plugin_id` (a string). `GET /api/workspaces/{ws}/skills` keys a skill by `skill_id` and
 * `GET /api/agents/{id}/skills` by `id`; both are the same `skills.id`, which is also what
 * `POST /api/agents/{id}/skills` takes and `DELETE /api/agents/{id}/skills/{skill_id}` matches.
 */
export interface WorkspacePlugin {
  readonly id: string
  readonly name: string
  readonly version: string | null
  readonly description: string | null
  readonly category: string | null
  readonly verified: boolean
  readonly skillsCount: number
  readonly commandsCount: number
  readonly tokens: number
}

export interface WorkspaceSkill {
  readonly id: number
  readonly name: string
  readonly version: string | null
  readonly description: string | null
  readonly category: string | null
  readonly source: string | null
  readonly tokens: number
}

type JsonRecord = Readonly<Record<string, unknown>>

function isRecord(value: unknown): value is JsonRecord {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function text(value: unknown): string | null {
  return typeof value === 'string' && value ? value : null
}

function count(value: unknown): number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : 0
}

/** The list inside an answer: `{ items }`, `{ data }`, or a bare list. */
export function itemsOf(read: unknown): readonly unknown[] {
  if (Array.isArray(read)) return read
  if (!isRecord(read)) return []
  const inner = read.items ?? read.data
  return Array.isArray(inner) ? inner : []
}

function pluginOf(item: unknown): WorkspacePlugin | null {
  if (!isRecord(item)) return null
  const id = text(item.plugin_id)
  const name = text(item.name)
  if (!id || !name) return null
  return {
    id,
    name,
    version: text(item.version),
    description: text(item.description),
    category: text(item.category_name),
    verified: item.security_status === 'safe',
    skillsCount: count(item.skills_count),
    commandsCount: count(item.commands_count),
    tokens: count(item.token_estimate),
  }
}

function skillOf(item: unknown): WorkspaceSkill | null {
  if (!isRecord(item)) return null
  const id = item.skill_id
  const name = text(item.name)
  if (typeof id !== 'number' || !name) return null
  return {
    id,
    name,
    version: text(item.skill_version),
    description: text(item.description),
    category: text(item.category),
    source: text(item.skill_source),
    tokens: count(item.estimated_tokens),
  }
}

export function workspacePluginsOf(read: unknown): WorkspacePlugin[] {
  return itemsOf(read).map(pluginOf).filter((item): item is WorkspacePlugin => item !== null)
}

export function workspaceSkillsOf(read: unknown): WorkspaceSkill[] {
  return itemsOf(read).map(skillOf).filter((item): item is WorkspaceSkill => item !== null)
}

/** The agent's plugins, by `plugin_id`. */
export function assignedPluginIdsOf(read: unknown): ReadonlySet<string> {
  const ids = itemsOf(read).map((item) => (isRecord(item) ? text(item.plugin_id) : null))
  return new Set(ids.filter((id): id is string => id !== null))
}

/** The agent's skills, by `id` (the same number the workspace list calls `skill_id`). */
export function assignedSkillIdsOf(read: unknown): ReadonlySet<number> {
  const ids = itemsOf(read).map((item) => (isRecord(item) ? item.id : null))
  return new Set(ids.filter((id): id is number => typeof id === 'number'))
}

/** A new set with `id` switched. */
export function toggled<T>(ids: ReadonlySet<T>, id: T): ReadonlySet<T> {
  const next = new Set(ids)
  if (next.has(id)) next.delete(id)
  else next.add(id)
  return next
}

/** What a Save would change: the ids switched on and the ids switched off since the last save, each in its set's order. */
export interface SwitchChanges<K> {
  readonly added: readonly K[]
  readonly removed: readonly K[]
}

export function changesOf<K>(saved: ReadonlySet<K>, on: ReadonlySet<K>): SwitchChanges<K> {
  return {
    added: Array.from(on).filter((id) => !saved.has(id)),
    removed: Array.from(saved).filter((id) => !on.has(id)),
  }
}

/** True when both sets hold the same ids, whatever their order: nothing to save. */
export function sameIds<K>(saved: ReadonlySet<K>, on: ReadonlySet<K>): boolean {
  return saved.size === on.size && Array.from(on).every((id) => saved.has(id))
}

/** A set with the changes laid over it: its own order first, then the added ids. */
export function withChanges<K>(ids: ReadonlySet<K>, { added, removed }: SwitchChanges<K>): ReadonlySet<K> {
  const gone = new Set(removed)
  return new Set([...Array.from(ids).filter((id) => !gone.has(id)), ...added])
}

/** How many of the listed rows are on. */
export function onCount<K>(rows: readonly { readonly id: K }[], on: ReadonlySet<K>): number {
  return rows.filter((row) => on.has(row.id)).length
}

/** The popup's header estimate: the tokens of the listed rows that are on. */
export function assignedTokens<K>(rows: readonly { readonly id: K; readonly tokens: number }[], on: ReadonlySet<K>): number {
  return rows.filter((row) => on.has(row.id)).reduce((sum, row) => sum + row.tokens, 0)
}

/** What the Skills filter reads of a row. */
interface Filterable<K> {
  readonly id: K
  readonly name: string
  readonly description: string | null
}

/** True when the filter would hide something: some text once trimmed, or "On only". */
export function isFiltering(text: string, onOnly: boolean): boolean {
  return onOnly || text.trim() !== ''
}

/**
 * The rows the Skills filter shows (D31): those whose name or description holds the text, anywhere, whatever
 * the case and the spaces around it; and, with `onOnly`, only the ones in `on`. A view only: it changes nothing
 * about which rows are on. The list passes as `on` what is on now and what was on at the last save, so a row
 * switched off while "On only" is active stays in view until it is saved, and keyboard focus stays on its switch.
 */
export function filterRows<K, R extends Filterable<K>>(
  rows: readonly R[], on: ReadonlySet<K>, text: string, onOnly: boolean,
): readonly R[] {
  const needle = text.trim().toLowerCase()
  return rows.filter((row) => {
    if (onOnly && !on.has(row.id)) return false
    if (needle === '') return true
    return row.name.toLowerCase().includes(needle) || (row.description ?? '').toLowerCase().includes(needle)
  })
}
