/** PRD-315 2.20 — an agent's model is its real name, or "Default model" when it stores none; never a guess. */
import { describe, expect, it } from 'vitest'

import { agentModelName } from '../model-name'
import { modelLineOf } from '../page/agent-head-model'
import { asPageAgent } from '../page/agent-page-types'
import { modelNameOf } from '../roster/roster-icon'

function agentWith(modelId: string | null) {
  const agent = asPageAgent({
    id: 1, name: 'Invoice Desk', status: 'active',
    agent_model_config: modelId === null ? null : { provider: 'openrouter', model_id: modelId },
  })
  if (!agent) throw new Error('fixture is not an agent')
  return agent
}

describe('agentModelName', () => {
  it('is the stored id without the maker in front', () => {
    expect(agentModelName('anthropic/claude-opus-4.6')).toBe('claude-opus-4.6')
    expect(agentModelName('claude-sonnet-4-5')).toBe('claude-sonnet-4-5')
    expect(agentModelName('gpt-4o')).toBe('gpt-4o')
  })

  it('says Default model when none is set', () => {
    for (const none of [undefined, null, '', '  ', 42]) expect(agentModelName(none)).toBe('Default model')
  })
})

describe('the Roster and the agent page', () => {
  it('name the stored model', () => {
    expect(modelNameOf(agentWith('anthropic/claude-opus-4.6'))).toBe('claude-opus-4.6')
  })

  it('both say Default model for an agent that stores none', () => {
    expect(modelNameOf(agentWith(null))).toBe('Default model')
    expect(modelLineOf(agentWith(null))).toBe('Default model')
  })
})
