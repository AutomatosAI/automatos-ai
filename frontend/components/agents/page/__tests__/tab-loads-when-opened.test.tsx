/**
 * An agent's page has seven tabs and shows one: a tab's code is fetched when the tab is first opened, and rows hold
 * its place until it is there. The New agent form draws no tab, so it loads none. Each stand-in below notes that its
 * module was loaded.
 */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const tabs = vi.hoisted(() => {
  const loaded: string[] = []
  const standIn = (id: string) => {
    loaded.push(id)
    return { default: ({ active }: { active: boolean }) => <p>{`${id} ${active ? 'open' : 'hidden'}`}</p> }
  }
  return { loaded, standIn }
})

vi.mock('next/dynamic', async () => ({
  default: (await import('@/components/settings/shell/__tests__/dynamic-double')).dynamicDouble,
}))
vi.mock('../tabs/general-tab', () => tabs.standIn('general'))
vi.mock('../tabs/persona-tab', () => tabs.standIn('persona'))
vi.mock('../tabs/capabilities-tab', () => tabs.standIn('capabilities'))
vi.mock('../tabs/model-tab', () => tabs.standIn('model'))
vi.mock('../tabs/tools-tab', () => tabs.standIn('tools'))
vi.mock('../tabs/heartbeat-tab', () => tabs.standIn('heartbeat'))
vi.mock('../tabs/activity-tab', () => tabs.standIn('activity'))

import type { AgentPageTab } from '@/lib/agents/agent-address'
import { AGENT_TAB_COMPONENTS } from '../tabs/tab-registry'

const TABS = Object.keys(AGENT_TAB_COMPONENTS) as AgentPageTab[]

afterEach(cleanup)

describe('an agent page tab loads when it is opened', () => {
  it('loads none until one is opened, then that one only', async () => {
    expect(tabs.loaded).toEqual([])
    const General = AGENT_TAB_COMPONENTS.general
    render(<General active />)
    expect(screen.getByTestId('agent-tab-loading')).toBeInTheDocument()

    expect(await screen.findByText('general open')).toBeInTheDocument()
    expect(screen.queryByTestId('agent-tab-loading')).toBeNull()
    expect(tabs.loaded).toEqual(['general'])
  })

  it.each(TABS)('%s draws its own tab, told whether it is the open one', async (id) => {
    const Tab = AGENT_TAB_COMPONENTS[id]
    render(<Tab active={false} />)
    expect(await screen.findByText(`${id} hidden`)).toBeInTheDocument()
  })
})
