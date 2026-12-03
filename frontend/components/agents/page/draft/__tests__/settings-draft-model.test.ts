/**
 * PRD-290 US-105 — the settings that General, Model and Tools share: the form read from the agent, which
 * tabs are dirty, and the agent update's body (the popup's, without the values nothing reads).
 */
import { describe, expect, it, vi } from 'vitest'

vi.mock('@/lib/api-client', () => ({ apiClient: { get: vi.fn(() => Promise.reject(new Error('offline'))) } }))

import { asPageAgent } from '../../agent-page-types'
import type { PageAgent } from '../../agent-page-types'
import {
  agentUpdatePayload, categoryOf, dirtyFieldsOf, dirtySettingsTabs, modelConfigOf, settingsFormOf, storedAgentType,
} from '../settings-draft-model'
import type { SettingsForm } from '../settings-draft-model'

const DEAD_KEYS = [
  'priority_level', 'auto_start', 'max_concurrent_tasks', 'retry_attempts', 'timeout_seconds', 'resource_limits',
  'memory_mb', 'cpu_percent', 'network_bandwidth', 'environment', 'logging_level', 'performance_monitoring',
  'skill_assignments',
]

function agentOf(extra: Record<string, unknown> = {}): PageAgent {
  const agent = asPageAgent({
    id: 12, name: 'Invoice Desk', description: 'Reads invoices', job_title: 'Clerk', agent_type: 'security_expert',
    status: 'active', marketplace_category: 'development', tags: ['invoices', 'ap'],
    configuration: { runtime: 'api', priority_level: 'high', auto_start: true, category: 'development' },
    tools: [{ id: 5, name: 'GMAIL' }, { id: 9, name: 'SLACK' }],
    skills: [{ id: 3, name: 'Search' }],
    ...extra,
  })
  if (!agent) throw new Error('not an agent')
  return agent
}

const MODEL_READ = { model_config: { provider: 'openai', model_id: 'gpt-4o', temperature: 0.4 } }

function formOf(extra: Record<string, unknown> = {}): SettingsForm {
  return settingsFormOf(agentOf(extra), MODEL_READ)
}

/** Every key anywhere in a plain value, nested ones included. */
function keysIn(value: unknown): string[] {
  if (Array.isArray(value)) return value.flatMap(keysIn)
  if (typeof value !== 'object' || value === null) return []
  return Object.entries(value).flatMap(([key, inner]) => [key, ...keysIn(inner)])
}

describe('settingsFormOf', () => {
  it('reads the agent as the popup did, without the values nothing reads', () => {
    const form = formOf()
    expect(form).toMatchObject({
      name: 'Invoice Desk', description: 'Reads invoices', job_title: 'Clerk', tags: ['invoices', 'ap'],
      agent_type: 'development', assigned_tools: [5, 9],
      model_config: { provider: 'openai', model_id: 'gpt-4o', temperature: 0.4 },
    })
    expect(form.runtime_fields.runtime).toBe('api')
    expect(keysIn(form).filter((key) => DEAD_KEYS.includes(key))).toEqual([])
  })

  it('takes the category from the Marketplace, then the configuration, then the type', () => {
    expect(categoryOf({ marketplace_category: 'sales', configuration: { category: 'hr' }, agent_type: 'assistant' })).toBe('sales')
    expect(categoryOf({ marketplace_category: null, configuration: { category: 'hr' }, agent_type: 'assistant' })).toBe('hr')
    expect(categoryOf({ marketplace_category: null, configuration: null, agent_type: 'assistant' })).toBe('general')
    expect(categoryOf({ marketplace_category: null, configuration: null, agent_type: 'unknown' })).toBe('custom')
  })

  it("uses a new agent's defaults when no model_config is stored", () => {
    expect(modelConfigOf({ model_config: {} })).toMatchObject({ temperature: 0.7, max_tokens: 2000 })
    expect(modelConfigOf(MODEL_READ)).toEqual(MODEL_READ.model_config)
  })
})

describe('dirtySettingsTabs', () => {
  it('has none for the form as loaded', () => {
    const form = formOf()
    expect(dirtySettingsTabs(form, form)).toEqual([])
  })

  it('marks General, Model and Tools each by their own fields', () => {
    const saved = formOf()
    expect(dirtySettingsTabs({ ...saved, job_title: 'Senior clerk' }, saved)).toEqual(['general'])
    expect(dirtySettingsTabs({ ...saved, model_config: { ...saved.model_config, temperature: 0.9 } }, saved)).toEqual(['model'])
    expect(dirtySettingsTabs({ ...saved, runtime_fields: { ...saved.runtime_fields, runtime_profile: 'lean' } }, saved)).toEqual(['model'])
    expect(dirtySettingsTabs({ ...saved, assigned_tools: [5] }, saved)).toEqual(['tools'])
    expect(dirtySettingsTabs({ ...saved, name: 'X', assigned_tools: [5] }, saved)).toEqual(['general', 'tools'])
  })

  it('is clean again when a change is undone, and ticking the same apps in another order changes nothing', () => {
    const saved = formOf()
    expect(dirtyFieldsOf({ ...saved, name: 'Invoice Desk' }, saved)).toEqual([])
    expect(dirtyFieldsOf({ ...saved, assigned_tools: [9, 5] }, saved)).toEqual([])
    expect(dirtyFieldsOf({ ...saved, model_config: { temperature: 0.4, model_id: 'gpt-4o', provider: 'openai' } }, saved)).toEqual([])
  })
})

describe('agentUpdatePayload', () => {
  it('sends the identity, the category rule, the tags and the tools, and none of the values nothing reads', () => {
    const saved = formOf()
    const payload = agentUpdatePayload({ ...saved, name: 'Invoices', job_title: '  Clerk  ', tags: [' a ', '', 'b'] }, saved, 'security_expert')
    expect(payload).toEqual({
      name: 'Invoices', description: 'Reads invoices', job_title: 'Clerk', agent_type: 'security_expert',
      marketplace_category: 'development', tags: ['a', 'b'], tool_ids: [5, 9],
    })
    expect(keysIn(payload).filter((key) => DEAD_KEYS.includes(key))).toEqual([])
  })

  it('carries the configuration, with the runtime keys, when the category changes', () => {
    const saved = formOf()
    const payload = agentUpdatePayload({ ...saved, agent_type: 'analytics' }, saved, 'security_expert')
    expect(payload.agent_type).toBe('data_analyst')
    expect(payload.configuration).toEqual({ category: 'analytics', runtime: 'api' })
    expect(keysIn(payload).filter((key) => DEAD_KEYS.includes(key) || key === 'tags')).toEqual(['tags'])
  })

  it("carries a session agent's runtime keys when the runtime changes", () => {
    const saved = formOf()
    const runtime_fields = { ...saved.runtime_fields, runtime: 'cli' as const, cli_provider: 'claude', cli_working_directory: ' /w ' }
    const payload = agentUpdatePayload({ ...saved, runtime_fields }, saved, 'security_expert')
    expect(payload.configuration).toMatchObject({
      category: 'development', runtime: 'cli', provider: 'claude', working_directory: '/w', worktree_per_ticket: true,
    })
  })
})

describe('storedAgentType', () => {
  it("keeps a specialised type that belongs to the category, as the popup did", () => {
    expect(storedAgentType('development', 'security_expert')).toBe('security_expert')
    expect(storedAgentType('research', 'researcher')).toBe('researcher')
  })

  it("takes the category's own type otherwise", () => {
    expect(storedAgentType('analytics', 'security_expert')).toBe('data_analyst')
    expect(storedAgentType('marketing', 'security_expert')).toBe('custom')
  })
})
