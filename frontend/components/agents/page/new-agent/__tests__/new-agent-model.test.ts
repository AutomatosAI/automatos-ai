/**
 * PRD-291 §4.6, O4 — the New agent form's rules: what it requires, when leaving asks, the create's body for
 * an API agent and a session agent, and the new agent's number from the answer.
 */
import { describe, expect, it } from 'vitest'

import { DEFAULT_RUNTIME_FIELDS, runtimeConfiguration } from '@/components/agents/runtime-section'
import {
  EMPTY_NEW_AGENT, createAgentPayload, createdAgentIdOf, hasValues, missingFields, parseTags,
} from '../new-agent-model'
import { notCreated } from '../new-agent-copy'

const FILLED = { ...EMPTY_NEW_AGENT, category: 'analytics', name: '  Ledger Watch ', description: ' Reads the ledger ', tags: 'ap, finance,, ' }
const DEAD_KEYS = ['priority_level', 'auto_start', 'resource_limits', 'logging_level', 'max_concurrent_tasks', 'model_config', 'tool_ids']

describe('the form', () => {
  it('requires a category and a name that is not blank', () => {
    expect(missingFields(EMPTY_NEW_AGENT)).toEqual(['category', 'name'])
    expect(missingFields({ ...EMPTY_NEW_AGENT, category: 'hr', name: '   ' })).toEqual(['name'])
    expect(missingFields(FILLED)).toEqual([])
  })

  it('has values once anything is typed or chosen', () => {
    expect(hasValues(EMPTY_NEW_AGENT)).toBe(false)
    expect(hasValues({ ...EMPTY_NEW_AGENT, tags: 'a' })).toBe(true)
    expect(hasValues({ ...EMPTY_NEW_AGENT, category: 'hr' })).toBe(true)
    expect(hasValues({ ...EMPTY_NEW_AGENT, runtime: 'cli' })).toBe(true)
  })

  it('splits tags on commas and drops the empty ones', () => {
    expect(parseTags('ap, finance,, ')).toEqual(['ap', 'finance'])
    expect(parseTags('')).toEqual([])
  })
})

describe("the create's body", () => {
  it("is an API agent's, with the category mapped to the stored type", () => {
    expect(createAgentPayload(FILLED, false)).toEqual({
      name: 'Ledger Watch',
      agent_type: 'data_analyst',
      marketplace_category: 'analytics',
      description: 'Reads the ledger',
      tags: ['ap', 'finance'],
      configuration: { category: 'analytics', runtime: 'api' },
    })
  })

  it("stores a category with no type of its own as custom", () => {
    expect(createAgentPayload({ ...FILLED, category: 'legal' }, false).agent_type).toBe('custom')
  })

  it('is a session agent with only the runtime set, where session mode is on and the person chose it', () => {
    const body = createAgentPayload({ ...FILLED, runtime: 'cli' }, true)
    expect(body.configuration).toEqual({ category: 'analytics', ...runtimeConfiguration({ ...DEFAULT_RUNTIME_FIELDS, runtime: 'cli' }) })
    expect(body.configuration.runtime).toBe('cli')
  })

  it('is an API agent whenever session mode is off or not known yet', () => {
    expect(createAgentPayload({ ...FILLED, runtime: 'cli' }, false).configuration.runtime).toBe('api')
    expect(createAgentPayload({ ...FILLED, runtime: 'cli' }, null).configuration.runtime).toBe('api')
  })

  it('carries none of the keys nothing reads, and names no model', () => {
    const body = createAgentPayload(FILLED, true) as unknown as Record<string, unknown>
    for (const key of DEAD_KEYS) expect(body).not.toHaveProperty(key)
    expect(body.configuration).not.toHaveProperty('specializations')
    expect(body.configuration).not.toHaveProperty('tags')
  })
})

describe('the answer', () => {
  it("gives the new agent's number, or null for an answer that is not an agent", () => {
    expect(createdAgentIdOf({ id: 42, name: 'Ledger Watch' })).toBe(42)
    expect(createdAgentIdOf({ id: '42' })).toBeNull()
    expect(createdAgentIdOf(null)).toBeNull()
  })

  it("says why a refused create was refused, and keeps internals out", () => {
    expect(notCreated('Agent with this name already exists')).toBe('The agent was not created: Agent with this name already exists.')
    expect(notCreated(null)).toBe('The agent was not created. Try again.')
  })
})
