/**
 * PRD-286 Wave 3 — the configuration page's ticked apps (use-agent-tool-ids.ts). The agent is read
 * again every 10 s; its apps load into the form with every read unless the person changed the
 * ticks since the last load, save or discard. Nothing else in the form holds them back, so a save
 * never sends a `tool_ids` that is missing the agent's apps.
 */
import { act, renderHook } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { stableToolId } from '@/lib/tools/stable-tool-id'
import { useAgentToolIds } from '../use-agent-tool-ids'

interface Props {
  readonly agent: unknown
  readonly agentKey: string | null
}

const AGENT_A = { id: 1, tools: [{ id: 9, name: 'SLACK' }, { id: null, name: 'ACME' }] }
const AGENT_B = { id: 2, tools: [{ id: 3, name: 'GMAIL' }] }
const A_IDS = [9, stableToolId('ACME')]

function setup(initial: Props) {
  return renderHook((props: Props) => useAgentToolIds(props.agent, props.agentKey), { initialProps: initial })
}

describe('useAgentToolIds', () => {
  it('loads the agent’s apps when its read arrives after the form opened, whatever else was edited', () => {
    const hook = setup({ agent: undefined, agentKey: '1' })
    expect(hook.result.current.ids).toEqual([])

    hook.rerender({ agent: AGENT_A, agentKey: '1' })

    expect(hook.result.current.ids).toEqual(A_IDS)
  })

  it('a fresh read of the same agent loads its apps again while the ticks are untouched', () => {
    const hook = setup({ agent: AGENT_A, agentKey: '1' })

    hook.rerender({ agent: { ...AGENT_A, tools: [{ id: 9, name: 'SLACK' }] }, agentKey: '1' })

    expect(hook.result.current.ids).toEqual([9])
  })

  it('keeps ticks the person changed across a re-read of the same agent', () => {
    const hook = setup({ agent: AGENT_A, agentKey: '1' })

    act(() => hook.result.current.update((ids) => [...ids, 5]))
    hook.rerender({ agent: { ...AGENT_A }, agentKey: '1' })

    expect(hook.result.current.ids).toEqual([...A_IDS, 5])
  })

  it('switching agent loads the other agent’s apps, even with changed ticks, and back again', () => {
    const hook = setup({ agent: AGENT_A, agentKey: '1' })
    act(() => hook.result.current.update(() => []))

    hook.rerender({ agent: AGENT_B, agentKey: '2' })
    expect(hook.result.current.ids).toEqual([3])

    hook.rerender({ agent: AGENT_A, agentKey: '1' })
    expect(hook.result.current.ids).toEqual(A_IDS)
  })

  it('after a save the next read loads the agent’s apps again', () => {
    const hook = setup({ agent: AGENT_A, agentKey: '1' })
    act(() => hook.result.current.update((ids) => [...ids, 5]))

    act(() => hook.result.current.saved())
    hook.rerender({ agent: { ...AGENT_A, tools: [...AGENT_A.tools, { id: 5, name: 'NOTION' }] }, agentKey: '1' })

    expect(hook.result.current.ids).toEqual([...A_IDS, 5])
    hook.rerender({ agent: AGENT_A, agentKey: '1' })
    expect(hook.result.current.ids).toEqual(A_IDS)
  })

  it('discard puts back the agent’s apps at once, and the next read loads again', () => {
    const hook = setup({ agent: AGENT_A, agentKey: '1' })
    act(() => hook.result.current.update(() => [42]))

    act(() => hook.result.current.discard())
    expect(hook.result.current.ids).toEqual(A_IDS)

    hook.rerender({ agent: AGENT_B, agentKey: '1' })
    expect(hook.result.current.ids).toEqual([3])
  })
})
