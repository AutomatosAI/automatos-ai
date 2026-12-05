/**
 * PRD-291 US-105 — the settings part keeps the person's edit against the agent's poll. Moved from the old
 * Configuration tab's guard on its ticked apps (a hook this page replaced): a newer read of the agent replaces
 * the form while it holds no change, so the ticks follow the agent's apps; once the person has changed
 * them, a poll overwrites nothing, and Discard goes back to what was loaded.
 */
import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/lib/api-client', () => ({ apiClient: { get: vi.fn(() => Promise.reject(new Error('offline'))) } }))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))
vi.mock('@/hooks/use-agent-api', () => ({ useUpdateAgentConfig: () => ({ mutateAsync: vi.fn() }) }))
vi.mock('@/hooks/use-model-api', () => ({ useUpdateAgentModelConfig: () => ({ mutateAsync: vi.fn() }) }))

import { asPageAgent } from '../../agent-page-types'
import type { PageAgent } from '../../agent-page-types'
import { useDraft } from '@/components/shared/page/draft/draft-registry'
import { AgentDraftProvider } from '../../agent-draft'
import { SettingsDraftProvider, useSettingsDraft } from '../settings-draft'

const MODEL_READ = { model_config: { provider: 'openai', model_id: 'gpt-4o' } }

function agentWithTools(toolIds: readonly number[]): PageAgent {
  const agent = asPageAgent({
    id: 12, name: 'Invoice Desk', agent_type: 'custom', status: 'active',
    tools: toolIds.map((id) => ({ id, name: `APP_${id}` })),
  })
  if (!agent) throw new Error('not an agent')
  return agent
}

function Ticks() {
  const { form, updateToolIds } = useSettingsDraft()
  const { discardAll } = useDraft()
  return (
    <div>
      <span data-testid="ticks">{[...form.assigned_tools].sort((a, b) => a - b).join(',')}</span>
      <button type="button" onClick={() => updateToolIds((ids) => [...ids, 7])}>tick 7</button>
      <button type="button" onClick={discardAll}>discard</button>
    </div>
  )
}

function page(agent: PageAgent) {
  return (
    <AgentDraftProvider>
      <SettingsDraftProvider agent={agent} modelRead={MODEL_READ}>
        <Ticks />
      </SettingsDraftProvider>
    </AgentDraftProvider>
  )
}

afterEach(() => {
  cleanup()
})

describe('SettingsDraftProvider against the poll', () => {
  it("takes a newer read of the agent's apps while nothing is changed", () => {
    const { rerender } = render(page(agentWithTools([5])))
    expect(screen.getByTestId('ticks')).toHaveTextContent('5')

    rerender(page(agentWithTools([5, 9])))

    expect(screen.getByTestId('ticks')).toHaveTextContent('5,9')
  })

  it('keeps the changed ticks when the agent is read again, and Discard goes back to what was loaded', () => {
    const { rerender } = render(page(agentWithTools([5])))
    act(() => screen.getByText('tick 7').click())
    expect(screen.getByTestId('ticks')).toHaveTextContent('5,7')

    rerender(page(agentWithTools([5, 9])))
    expect(screen.getByTestId('ticks')).toHaveTextContent('5,7')

    act(() => screen.getByText('discard').click())
    expect(screen.getByTestId('ticks')).toHaveTextContent('5')
  })
})
