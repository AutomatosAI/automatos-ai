/**
 * PRD-293 US-404, US-207 — Auto's settings as the section reads, edits and saves them, as pure functions.
 *
 * The read (`GET /api/workspaces/current/orchestrator`) carries the values, and beside them each setting's
 * default, the paths a value is stored for and the paths a reset can take back (`@/lib/settings/auto-settings`).
 * A row is "Changed" when a value is stored for it and it differs from its default; it offers Reset when its
 * path is one a reset takes back.
 *
 * Edits are kept apart from the read, by path, and only while they differ from it. Save sends only the changed
 * fields (`payloadOf`): a heartbeat or a model field inside its block (the route merges each block key by key),
 * Auto's model as its provider and model together, a new soul with the personality it belongs to, and the
 * thinking level by the dial's own rule (`savedThinkingLevel`): never while the dial's answer is unknown.
 *
 * PRD-300: the model for dashboards (`dashboards_model`) is a pair like Auto's model: picked, saved and reset
 * together. The read says null for "Same as Auto", its default; Reset takes a chosen one back to it.
 */
import { canonicalProvider } from '@/lib/api/model-policy'
import { isStored } from '@/lib/settings/auto-settings'
import type { AutoSettingPath, AutoSettingsFacts } from '@/lib/settings/auto-settings'
import { savedThinkingLevel } from '@/components/settings/orchestrator-settings-config'
import type { LLMConfig, OrchestratorConfig, ThinkingSupport } from '@/components/settings/orchestrator-settings-config'
import type { AutoCardId } from './copy'

/** The read: the values (Auto's model is null when Auto's row could not be read) and the facts beside them. */
export type AutoRead = Omit<OrchestratorConfig, 'llm'> & { readonly llm: LLMConfig | null } & AutoSettingsFacts

export type AutoValue = string | number | boolean

/** The edits not yet saved, by path; a path is here only while its value differs from the read. */
export type AutoEdits = Readonly<Record<AutoSettingPath, AutoValue>>

export const NO_EDITS: AutoEdits = Object.freeze({})

const SEPARATOR = '.'
const LLM = 'llm'
const PROVIDER_PATH = 'llm.provider'
export const MODEL_PATH = 'llm.model_id'
const DASHBOARDS_MODEL = 'dashboards_model'
export const DASHBOARDS_PROVIDER_PATH = 'dashboards_model.provider'
export const DASHBOARDS_MODEL_PATH = 'dashboards_model.model_id'
const THINKING_PATH = 'thinking_level'
const SOUL_PATH = 'custom_soul'
const PERSONALITY_PATH = 'personality_mode'

/** A model is one choice: its provider and model are edited, saved and reset together. */
const PAIR: readonly AutoSettingPath[] = [PROVIDER_PATH, MODEL_PATH]
const DASHBOARDS_PAIR: readonly AutoSettingPath[] = [DASHBOARDS_PROVIDER_PATH, DASHBOARDS_MODEL_PATH]
const PAIRS: readonly (readonly AutoSettingPath[])[] = [PAIR, DASHBOARDS_PAIR]

/** Every row of the form, in the order the cards draw them. */
const ROW_PATHS: readonly AutoSettingPath[] = [
  MODEL_PATH, DASHBOARDS_MODEL_PATH, 'llm.temperature', 'llm.max_tokens', THINKING_PATH,
  PERSONALITY_PATH, SOUL_PATH, 'communication_style', 'proactive_level', 'preferred_channel',
  'heartbeat.enabled', 'heartbeat.interval_minutes', 'heartbeat.active_hours_start', 'heartbeat.active_hours_end',
  'heartbeat.timezone', 'heartbeat.checklist', 'harness.mode',
]

const CARD_OF_HEAD: Readonly<Record<string, AutoCardId>> = {
  llm: 'model',
  dashboards_model: 'model',
  thinking_level: 'thinking',
  personality_mode: 'personality',
  custom_soul: 'personality',
  communication_style: 'personality',
  proactive_level: 'personality',
  preferred_channel: 'personality',
  heartbeat: 'heartbeat',
  harness: 'review',
}

const CARD_ORDER: readonly AutoCardId[] = ['model', 'thinking', 'personality', 'acting', 'heartbeat', 'review']

function recordOf(value: unknown): Readonly<Record<string, unknown>> | null {
  return value !== null && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, unknown>) : null
}

/** The value at `path` (`heartbeat.interval_minutes`) when it is text, a number or a switch; else undefined. */
function valueAt(source: unknown, path: AutoSettingPath): AutoValue | undefined {
  const found = path.split(SEPARATOR).reduce<unknown>((value, key) => recordOf(value)?.[key], source)
  return typeof found === 'string' || typeof found === 'number' || typeof found === 'boolean' ? found : undefined
}

/** What a row shows: its edit, else the value read. */
export function shownValue(read: AutoRead, edits: AutoEdits, path: AutoSettingPath): AutoValue | undefined {
  return path in edits ? edits[path] : valueAt(read, path)
}

/** The edits with `path` set to `value`; a value equal to the read's is no edit. A new object. */
export function withEdit(read: AutoRead, edits: AutoEdits, path: AutoSettingPath, value: AutoValue): AutoEdits {
  const rest = Object.fromEntries(Object.entries(edits).filter(([key]) => key !== path))
  return valueAt(read, path) === value ? rest : { ...rest, [path]: value }
}

/** The edits with Auto's model picked: the provider and the model together. */
export function withModel(read: AutoRead, edits: AutoEdits, provider: string, modelId: string): AutoEdits {
  return withEdit(read, withEdit(read, edits, PROVIDER_PATH, provider), MODEL_PATH, modelId)
}

/** The edits with the model for dashboards picked: the provider and the model together. */
export function withDashboardsModel(read: AutoRead, edits: AutoEdits, provider: string, modelId: string): AutoEdits {
  return withEdit(read, withEdit(read, edits, DASHBOARDS_PROVIDER_PATH, provider), DASHBOARDS_MODEL_PATH, modelId)
}

/** The paths a reset of `path` takes back: a model's pair together, any other path alone. */
export function resetGroup(path: AutoSettingPath): readonly AutoSettingPath[] {
  return PAIRS.find((pair) => pair.includes(path)) ?? [path]
}

/** The edits without these paths. A new object. */
export function withoutPaths(edits: AutoEdits, paths: readonly AutoSettingPath[]): AutoEdits {
  return Object.fromEntries(Object.entries(edits).filter(([key]) => !paths.includes(key)))
}

/** A value is stored for the row and it differs from its default. */
export function isChanged(read: AutoRead, path: AutoSettingPath): boolean {
  return isStored(read, path) && valueAt(read, path) !== valueAt(read.defaults, path)
}

/** A reset can take the row back to its default. */
export function canReset(read: AutoRead, path: AutoSettingPath): boolean {
  return read.reset_paths.includes(path)
}

/** The changed rows a reset can take back, in the form's order: what "Reset this section" changes. */
export function resettableChanged(read: AutoRead): readonly AutoSettingPath[] {
  return ROW_PATHS.filter((path) => isChanged(read, path) && canReset(read, path))
}

function cardOf(path: AutoSettingPath): AutoCardId | undefined {
  return CARD_OF_HEAD[path.split(SEPARATOR)[0]]
}

/** The cards that hold an edit, in the form's order. */
export function editedCards(edits: AutoEdits): readonly AutoCardId[] {
  const cards = new Set(Object.keys(edits).map(cardOf))
  return CARD_ORDER.filter((card) => cards.has(card))
}

/** A card holds a changed row. */
export function cardChanged(read: AutoRead, card: AutoCardId): boolean {
  return ROW_PATHS.some((path) => cardOf(path) === card && isChanged(read, path))
}

type Body = Readonly<Record<string, unknown>>

/** The edits, nested by block: `{heartbeat: {interval_minutes: 60}, communication_style: 'concise'}`. */
function nested(edits: AutoEdits): Body {
  return Object.entries(edits).reduce<Body>((body, [path, value]) => {
    const [head, key] = path.split(SEPARATOR)
    if (key === undefined) return { ...body, [head]: value }
    return { ...body, [head]: { ...(recordOf(body[head]) ?? {}), [key]: value } }
  }, {})
}

/** A model as the save sends it: the pair as shown, its provider in the catalogue's spelling. */
function modelPair(read: AutoRead, edits: AutoEdits, [providerPath, modelPath]: readonly AutoSettingPath[]): Body {
  const provider = String(shownValue(read, edits, providerPath) ?? '')
  return { provider: canonicalProvider(provider) || provider, model_id: shownValue(read, edits, modelPath) }
}

/** The body with the model for dashboards as one pair, when either half is edited. */
function withDashboardsPair(read: AutoRead, edits: AutoEdits, body: Body): Body {
  const edited = DASHBOARDS_PAIR.some((path) => path in edits)
  return edited ? { ...body, [DASHBOARDS_MODEL]: modelPair(read, edits, DASHBOARDS_PAIR) } : body
}

/**
 * What Save sends: only the changed fields, and the thinking level the dial's rule gives for what it shows,
 * when that differs from the level read. Nothing for the level while the dial's answer is unknown.
 */
export function payloadOf(read: AutoRead, edits: AutoEdits, support: ThinkingSupport): Body {
  const body = nested(withoutPaths(edits, [THINKING_PATH]))
  const llm = recordOf(body[LLM])
  const pairEdited = PAIR.some((path) => path in edits)
  const withLLM = withDashboardsPair(read, edits, llm && pairEdited ? { ...body, [LLM]: { ...llm, ...modelPair(read, edits, PAIR) } } : body)
  const withSoul = SOUL_PATH in edits ? { ...withLLM, [PERSONALITY_PATH]: shownValue(read, edits, PERSONALITY_PATH) } : withLLM
  const level = savedThinkingLevel(String(shownValue(read, edits, THINKING_PATH) ?? ''), support)
  return level === undefined || level === read.thinking_level ? withSoul : { ...withSoul, [THINKING_PATH]: level }
}

/** The read's shape is checked before anything draws it: a read the section cannot use is a failed load. */
export function autoReadOf(body: unknown): AutoRead {
  const fields = recordOf(body)
  const ok = fields !== null && recordOf(fields.heartbeat) !== null && recordOf(fields.harness) !== null
    && recordOf(fields.defaults) !== null && Array.isArray(fields.stored) && Array.isArray(fields.reset_paths)
  if (!ok) throw new Error("Auto's settings came back in a shape Settings cannot read.")
  return body as AutoRead
}
