/**
 * PRD-291 §4.5 — the settings that General, Model and Tools share, as pure functions: the form read from
 * the agent, which fields and tabs differ from what was loaded, and the body of the agent's update.
 *
 * Moved from the Configure popup, with two of its calls (`PUT /api/agents/{id}`, then
 * `PUT /api/agents/{id}/model-config`) and its category rule. Left out, because nothing reads them (D6):
 * priority level, auto start, max concurrent tasks, retries, timeout, the resource limits, environment,
 * logging level and performance monitoring. The update route merges `configuration` into what is stored
 * (`orchestrator/api/agents.py`, `_update_agent_settings`), so a key left out keeps its stored value.
 * Also left out: the popup's `skill_assignments`, a field the update route does not have (Pydantic drops
 * it), and `tags` inside `configuration`, which the backend strips on read.
 */
import { normalizeRuntimeFields, runtimeConfiguration, runtimeFieldsFromConfiguration } from '@/components/agents/runtime-section'
import type { RuntimeFields } from '@/components/agents/runtime-section'
import { assignedToolIds } from '@/components/agents/tools-picker/agent-tool'
import { CATEGORY_TO_DB_MAP, DB_TO_CATEGORY_MAP, LEGACY_CATEGORY_MAP } from '@/lib/agent-constants'
import type { AgentPageTab } from '@/lib/agents/agent-address'
import { getDefaultModelConfig } from '@/lib/llm-defaults'
import type { PageAgent } from '../agent-page-types'

/** The agent's model_config as the Model tab edits it; the save sends it whole. */
export interface AgentModelConfig {
  readonly provider?: string
  readonly model_id?: string
  readonly temperature?: number
  readonly max_tokens?: number
  readonly top_p?: number
  readonly frequency_penalty?: number
  readonly presence_penalty?: number
  readonly [key: string]: unknown
}

export type AppAccessMode = 'all' | 'selected'

export interface SettingsForm {
  readonly name: string
  readonly description: string
  readonly job_title: string
  readonly tags: readonly string[]
  /** The category's id (`AGENT_CATEGORIES`); the save turns it into the stored `agent_type`. */
  readonly agent_type: string
  readonly model_config: AgentModelConfig
  /** PRD-318 US-302.4 (D1): whether this agent inherits every connected app or only ticked ones. */
  readonly app_access_mode: AppAccessMode
  /** The ticked apps' ids, as the Tools picker gives them. */
  readonly assigned_tools: readonly number[]
  /** PRD-297 US-101: the module ids this agent works with (`configuration.modules`). */
  readonly modules: readonly string[]
  /** PRD-311 Wave 1: the telemetry datasource UUIDs this agent can access (`configuration.telemetry_datasources`). */
  readonly telemetry_datasources: readonly string[]
  /** Runtime and every session field (`components/agents/runtime-section.tsx`). */
  readonly runtime_fields: RuntimeFields
  /** PRD-293 D26 as amended 18 Dec 2026: the agent's own thinking level (`configuration.thinking_level`), 'off' when none is stored. */
  readonly thinking_level: string
}

export type SettingsField = keyof SettingsForm

/** The tab each field is on, so the tab row can mark General, Model and Tools on their own. */
export const SETTINGS_FIELD_TABS: Readonly<Record<SettingsField, AgentPageTab>> = {
  name: 'general',
  description: 'general',
  job_title: 'general',
  tags: 'general',
  agent_type: 'general',
  model_config: 'model',
  runtime_fields: 'model',
  thinking_level: 'model',
  app_access_mode: 'tools',
  assigned_tools: 'tools',
  modules: 'tools',
  telemetry_datasources: 'tools',
}

const SETTINGS_FIELDS = Object.keys(SETTINGS_FIELD_TABS) as SettingsField[]
const SETTINGS_TABS: readonly AgentPageTab[] = ['general', 'model', 'tools']
const DEFAULT_CATEGORY = 'custom'
const DEFAULT_THINKING_LEVEL = 'off'

/**
 * The body of `PUT /api/agents/{id}`: only what changed. Every field of the route's `AgentUpdate` is
 * optional and applied only when sent, so a field left out keeps its stored value (an unchanged category
 * is not rewritten, and a tool assignment made elsewhere meanwhile is not overwritten).
 */
export interface AgentUpdatePayload {
  readonly name?: string
  readonly description?: string
  readonly job_title?: string
  readonly agent_type?: string
  readonly marketplace_category?: string
  readonly tags?: string[]
  /** The category when it changed, the runtime keys when a runtime field changed: merged into the stored one. */
  readonly configuration?: Record<string, unknown>
  readonly tool_ids?: number[]
  readonly app_access_mode?: AppAccessMode
}

function str(value: unknown): string {
  return typeof value === 'string' ? value : ''
}

/**
 * The popup's precedence: the Marketplace category, then the configuration's, then the type's. An old
 * Title Case category ('DevOps') reads as its category id ('development').
 */
export function categoryOf(agent: Pick<PageAgent, 'marketplace_category' | 'configuration' | 'agent_type'>): string {
  const stored = agent.marketplace_category || str(agent.configuration?.category) || DB_TO_CATEGORY_MAP[agent.agent_type] || DEFAULT_CATEGORY
  return LEGACY_CATEGORY_MAP[stored] ?? stored
}

/** The stored model_config, or a new agent's defaults when none is stored (as the popup did). */
export function modelConfigOf(read: unknown): AgentModelConfig {
  const stored = (read as { model_config?: unknown } | null | undefined)?.model_config
  const isConfig = typeof stored === 'object' && stored !== null && !Array.isArray(stored) && Object.keys(stored).length > 0
  return isConfig ? (stored as AgentModelConfig) : { ...getDefaultModelConfig() }
}

/** The module ids from `agent.configuration.modules`, deduplicated in order. */
export function modulesOf(configuration: PageAgent['configuration']): string[] {
  const raw = configuration?.modules
  if (!Array.isArray(raw)) return []
  return Array.from(new Set(raw.filter((id): id is string => typeof id === 'string' && id.trim().length > 0)))
}

/** The telemetry datasource ids from `agent.configuration.telemetry_datasources`, canonicalized and deduplicated in order. */
export function telemetryDatasourcesOf(configuration: PageAgent['configuration']): string[] {
  const raw = configuration?.telemetry_datasources
  if (!Array.isArray(raw)) return []
  return Array.from(
    new Set(
      raw
        .filter((id): id is string => typeof id === 'string' && id.trim().length > 0)
        .map((id) => id.trim().toLowerCase()),
    ),
  )
}

/** The agent's stored thinking level, or 'off' when it has none (`configuration.thinking_level`). */
export function thinkingLevelOf(configuration: PageAgent['configuration']): string {
  const stored = configuration?.thinking_level
  return typeof stored === 'string' && stored ? stored : DEFAULT_THINKING_LEVEL
}

export function appAccessModeOf(raw: unknown, assignedTools: readonly number[]): AppAccessMode {
  const stored = (raw as { app_access_mode?: unknown } | null | undefined)?.app_access_mode
  if (stored === 'all' || stored === 'selected') return stored
  return assignedTools.length > 0 ? 'selected' : 'all'
}

/** The form for an agent as loaded: `modelRead` is `GET /api/agents/{id}/model-config`'s answer. */
export function settingsFormOf(agent: PageAgent, modelRead: unknown): SettingsForm {
  return {
    name: agent.name,
    description: agent.description,
    job_title: agent.job_title,
    tags: [...agent.tags],
    agent_type: categoryOf(agent),
    model_config: modelConfigOf(modelRead),
    app_access_mode: appAccessModeOf(agent.raw, assignedToolIds(agent.raw)),
    assigned_tools: assignedToolIds(agent.raw),
    modules: modulesOf(agent.configuration),
    telemetry_datasources: telemetryDatasourcesOf(agent.configuration),
    runtime_fields: runtimeFieldsFromConfiguration(agent.configuration),
    thinking_level: thinkingLevelOf(agent.configuration),
  }
}

function canonical(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(canonical)
  if (typeof value !== 'object' || value === null) return value
  const entries = Object.entries(value as Record<string, unknown>).filter(([, v]) => v !== undefined)
  return Object.fromEntries(entries.sort(([a], [b]) => a.localeCompare(b)).map(([k, v]) => [k, canonical(v)]))
}

/** Plain-data equality: key order and undefined keys do not count; tool, module and datasource ids compare as sets. */
function sameField(field: SettingsField, a: unknown, b: unknown): boolean {
  const left =
    field === 'assigned_tools'
      ? [...(a as number[])].sort((x, y) => x - y)
      : field === 'modules' || field === 'telemetry_datasources'
        ? [...(a as string[])].sort()
        : a
  const right =
    field === 'assigned_tools'
      ? [...(b as number[])].sort((x, y) => x - y)
      : field === 'modules' || field === 'telemetry_datasources'
        ? [...(b as string[])].sort()
        : b
  return JSON.stringify(canonical(left)) === JSON.stringify(canonical(right))
}

/** The fields that differ from what was loaded or last saved. */
export function dirtyFieldsOf(form: SettingsForm, saved: SettingsForm): SettingsField[] {
  return SETTINGS_FIELDS.filter((field) => !sameField(field, form[field], saved[field]))
}

/** The tabs those fields are on, in the tab row's order. */
export function dirtySettingsTabs(form: SettingsForm, saved: SettingsForm): AgentPageTab[] {
  const tabs = new Set(dirtyFieldsOf(form, saved).map((field) => SETTINGS_FIELD_TABS[field]))
  return SETTINGS_TABS.filter((tab) => tabs.has(tab))
}

/** Whether a field rides the agent's update (every field but the model_config, which has its own call). */
export function isAgentUpdateField(field: SettingsField): boolean {
  return field !== 'model_config'
}

/**
 * The popup's rule: the category's stored type, except that a category that maps to `custom` keeps the
 * agent's own specialised type when that type already belongs to the category.
 */
export function storedAgentType(category: string, originalAgentType: string): string {
  const mapped = CATEGORY_TO_DB_MAP[category] || DEFAULT_CATEGORY
  const originalCategory = DB_TO_CATEGORY_MAP[originalAgentType] || DEFAULT_CATEGORY
  return mapped === DEFAULT_CATEGORY && originalCategory === category ? originalAgentType : mapped
}

function cleanTags(tags: readonly string[]): string[] {
  return tags.map((tag) => tag.trim()).filter((tag) => tag.length > 0)
}

type Dirty = ReadonlySet<SettingsField>

/** `part` when `changed`, else nothing, to spread into the payload. */
function when<T extends object>(changed: boolean, part: () => T): Partial<T> {
  return changed ? part() : {}
}

/** Who the agent is: each of name, description, job title and tags only when it changed. */
function identityPart(form: SettingsForm, dirty: Dirty): AgentUpdatePayload {
  return {
    ...when(dirty.has('name'), () => ({ name: form.name })),
    ...when(dirty.has('description'), () => ({ description: form.description })),
    ...when(dirty.has('job_title'), () => ({ job_title: form.job_title.trim() })),
    ...when(dirty.has('tags'), () => ({ tags: cleanTags(form.tags) })),
  }
}

/** The configuration keys that changed: category, runtime keys, modules, telemetry datasources and the thinking level; null when none did. */
function configurationPart(form: SettingsForm, dirty: Dirty, category: string): Record<string, unknown> | null {
  const configuration = {
    ...when(dirty.has('agent_type'), () => ({ category })),
    ...when(dirty.has('runtime_fields'), () => runtimeConfiguration(normalizeRuntimeFields(form.runtime_fields))),
    ...when(dirty.has('modules'), () => ({ modules: [...form.modules] })),
    ...when(dirty.has('telemetry_datasources'), () => ({ telemetry_datasources: [...form.telemetry_datasources] })),
    ...when(dirty.has('thinking_level'), () => ({ thinking_level: form.thinking_level })),
  }
  return Object.keys(configuration).length > 0 ? configuration : null
}

/** The body of the agent's update: only the fields that differ from `saved`. */
export function agentUpdatePayload(form: SettingsForm, saved: SettingsForm, originalAgentType: string): AgentUpdatePayload {
  const category = form.agent_type || DEFAULT_CATEGORY
  const dirty: Dirty = new Set(dirtyFieldsOf(form, saved))
  const configuration = configurationPart(form, dirty, category)
  return {
    ...identityPart(form, dirty),
    ...when(dirty.has('agent_type'), () => ({
      agent_type: storedAgentType(category, originalAgentType),
      marketplace_category: category,
    })),
    ...(configuration ? { configuration } : {}),
    ...when(dirty.has('assigned_tools') || dirty.has('app_access_mode'), () => {
      if (form.app_access_mode === 'all') return { app_access_mode: 'all' as const, tool_ids: [] }
      const sendMode = dirty.has('app_access_mode') || form.assigned_tools.length === 0
      return {
        ...(sendMode ? { app_access_mode: form.app_access_mode } : {}),
        tool_ids: form.assigned_tools.filter((id) => id != null),
      }
    }),
  }
}
