/**
 * PRD-291 §4.6, D15, O4 — the New agent form's values, what it requires, and the body of the create, as pure
 * functions.
 *
 * Moved from the old create wizard (a popup this page replaced): the create call (`POST /api/agents/`), the
 * category-to-stored-type rule (`CATEGORY_TO_DB_MAP`, the category itself kept as `marketplace_category` and
 * `configuration.category`), and the runtime riding `configuration`. Left out, because nothing reads them
 * (D6): `configuration.specializations`, and `configuration.tags` (the backend strips it on read; the
 * agent's `tags` are the one source). No priority level, auto start, resource limits or logging level is
 * sent. No tools are sent: the Tools tab sets them once the agent exists.
 *
 * The model: the body names none. The create route gives the new agent the workspace's default model, the
 * one Auto runs on there, inside the owner's limit (`new_agent_model_within_limit`, PRD-287 D23, US-404),
 * and refuses with the limit's sentence when that model is off the list.
 */
import { DEFAULT_RUNTIME_FIELDS, runtimeConfiguration } from '@/components/agents/runtime-section'
import type { RuntimeKind } from '@/components/agents/runtime-section'
import { CATEGORY_TO_DB_MAP } from '@/lib/agent-constants'

export interface NewAgentValues {
  /** The category id (`AGENT_CATEGORIES`); '' until one is chosen. */
  readonly category: string
  readonly name: string
  readonly description: string
  /** As typed: tags separated by commas. */
  readonly tags: string
  /** O4: 'cli' only where session mode is on and the person chose it. */
  readonly runtime: RuntimeKind
}

export const EMPTY_NEW_AGENT: NewAgentValues = {
  category: '',
  name: '',
  description: '',
  tags: '',
  runtime: DEFAULT_RUNTIME_FIELDS.runtime,
}

export type RequiredField = 'category' | 'name'

/** The body of `POST /api/agents/`. */
export interface CreateAgentPayload {
  readonly name: string
  readonly agent_type: string
  readonly marketplace_category: string
  readonly description: string
  readonly tags: string[]
  readonly configuration: Record<string, unknown>
}

const DEFAULT_STORED_TYPE = 'custom'
const TAG_SEPARATOR = ','

/** Whether the person has typed or chosen anything: then leaving asks first. */
export function hasValues(values: NewAgentValues): boolean {
  return (Object.keys(EMPTY_NEW_AGENT) as (keyof NewAgentValues)[]).some((key) => values[key] !== EMPTY_NEW_AGENT[key])
}

/** The required fields still empty, in the form's order. */
export function missingFields(values: NewAgentValues): RequiredField[] {
  const missing: RequiredField[] = []
  if (!values.category) missing.push('category')
  if (!values.name.trim()) missing.push('name')
  return missing
}

export function parseTags(typed: string): string[] {
  return typed.split(TAG_SEPARATOR).map((tag) => tag.trim()).filter((tag) => tag.length > 0)
}

/**
 * The create's body. A session agent (`runtime: 'cli'`) is only that: its CLI, model and folder are set
 * later on the Model tab, so its fragment is the runtime's defaults. Session mode off or not known yet
 * always gives an API agent.
 */
export function createAgentPayload(values: NewAgentValues, sessionModeOn: boolean | null): CreateAgentPayload {
  const runtime: RuntimeKind = sessionModeOn === true && values.runtime === 'cli' ? 'cli' : 'api'
  return {
    name: values.name.trim(),
    agent_type: CATEGORY_TO_DB_MAP[values.category] || DEFAULT_STORED_TYPE,
    marketplace_category: values.category,
    description: values.description.trim(),
    tags: parseTags(values.tags),
    configuration: {
      category: values.category,
      ...runtimeConfiguration({ ...DEFAULT_RUNTIME_FIELDS, runtime }),
    },
  }
}

/** The new agent's number from the create's answer; null when the answer is not an agent. */
export function createdAgentIdOf(answer: unknown): number | null {
  const id = (answer as { id?: unknown } | null | undefined)?.id
  return typeof id === 'number' && Number.isInteger(id) && id > 0 ? id : null
}
