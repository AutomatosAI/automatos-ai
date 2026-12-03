/**
 * PRD-291 — the agent as the page reads it: `GET /api/agents/{id}` for the open agent and `GET /api/agents/`
 * for the list, both through the existing hooks (`useAgent`, `useAgents`), which add `premium_icon`.
 *
 * The hooks hand back untyped JSON, so it is checked here, where it enters the page: a record without a
 * numeric `id` and a string `name` is not an agent. Every other field is read defensively, with the same
 * fallbacks the old screens used. Only the list's answer carries `unavailable` (the backend's
 * `with_unavailable` wraps the list route alone).
 */
import type { AgentAssignedTool } from '@/components/agents/tools-picker/agent-tool'
import { agentToolsOf } from '@/components/agents/tools-picker/agent-tool'
import type { SessionToolGapEntry } from '@/types/session-tools'

type JsonRecord = Readonly<Record<string, unknown>>

export interface PageAgentSkill {
  readonly id: number
  readonly name: string
}

export interface PageAgent {
  readonly id: number
  readonly name: string
  readonly description: string
  readonly job_title: string
  readonly agent_type: string
  /** As stored: 'active', 'inactive', 'training' or 'paused' (D9: anything but active reads as Paused). */
  readonly status: string
  readonly marketplace_category: string | null
  readonly tags: readonly string[]
  readonly configuration: JsonRecord | null
  /** The stored model_config (`{ provider, model_id, temperature, … }`), or null. */
  readonly agent_model_config: JsonRecord | null
  readonly skills: readonly PageAgentSkill[]
  readonly plugins: readonly JsonRecord[]
  readonly tools: readonly AgentAssignedTool[]
  /** The host's icon name for the agent's category, or null. */
  readonly premium_icon: string | null
  readonly is_system_agent: boolean
  readonly session_tool_gaps: readonly SessionToolGapEntry[] | null
  /** Why the agent cannot run now (no AI credit, no CLI host online): the list's answer only. */
  readonly unavailable: string | null
  readonly public_id: string | null
  readonly created_at: string | null
  readonly updated_at: string | null
  /** The whole record as the API answered it, for a field this type does not name yet. */
  readonly raw: JsonRecord
}

function isRecord(value: unknown): value is JsonRecord {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function text(value: unknown): string {
  return typeof value === 'string' ? value : ''
}

function textOrNull(value: unknown): string | null {
  return typeof value === 'string' && value !== '' ? value : null
}

function recordOrNull(value: unknown): JsonRecord | null {
  return isRecord(value) ? value : null
}

function skillsOf(value: unknown): PageAgentSkill[] {
  if (!Array.isArray(value)) return []
  return value
    .filter(isRecord)
    .filter((skill) => typeof skill.id === 'number' && typeof skill.name === 'string')
    .map((skill) => ({ id: skill.id as number, name: skill.name as string }))
}

function tagsOf(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((tag): tag is string => typeof tag === 'string') : []
}

/** The agent from one API record, or null when the record is not an agent. */
export function asPageAgent(value: unknown): PageAgent | null {
  if (!isRecord(value) || typeof value.id !== 'number' || typeof value.name !== 'string') return null
  return {
    id: value.id as number,
    name: value.name as string,
    description: text(value.description),
    job_title: text(value.job_title),
    agent_type: text(value.agent_type) || 'custom',
    status: text(value.status),
    marketplace_category: textOrNull(value.marketplace_category),
    tags: tagsOf(value.tags),
    configuration: recordOrNull(value.configuration),
    agent_model_config: recordOrNull(value.agent_model_config),
    skills: skillsOf(value.skills),
    plugins: Array.isArray(value.plugins) ? value.plugins.filter(isRecord) : [],
    tools: agentToolsOf(value),
    premium_icon: textOrNull(value.premium_icon),
    is_system_agent: value.is_system_agent === true,
    session_tool_gaps: Array.isArray(value.session_tool_gaps) ? (value.session_tool_gaps as SessionToolGapEntry[]) : null,
    unavailable: textOrNull(typeof value.unavailable === 'string' ? value.unavailable.trim() : null),
    public_id: textOrNull(value.public_id),
    created_at: textOrNull(value.created_at),
    updated_at: textOrNull(value.updated_at),
    raw: value,
  }
}

/** Every agent of a list answer; a row that is not an agent is left out. */
export function asPageAgents(value: unknown): PageAgent[] {
  if (!Array.isArray(value)) return []
  return value.map(asPageAgent).filter((agent): agent is PageAgent => agent !== null)
}
