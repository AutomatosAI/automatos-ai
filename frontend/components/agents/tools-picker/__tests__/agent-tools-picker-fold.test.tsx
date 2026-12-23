/**
 * PRD-315 6.4 — the agent Tools tab shows the apps the agent has first, and keeps every other connected app in a card
 * that starts closed and says how many it holds. The search finds a connected app in the closed card; a long list
 * shows its first rows; a tick inside the card is said on it until Save. Rendered for real over an apiClient double,
 * as agent-tools-picker.test.tsx.
 */
import { useCallback, useState } from 'react'
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/auth-hooks', () => ({ useAuth: () => ({ isLoaded: true, isSignedIn: true }) }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { role: 'owner' }, isLoading: false }),
}))

import { AgentToolsPicker } from '../agent-tools-picker'
import type { IdsUpdater } from '../agent-tools-picker'
import type { AgentAssignedTool } from '../agent-tool'
import { NO_APP_TICKED, SEARCH_PLACEHOLDER } from '../picker-copy'

function app(id: number, display: string) {
  return {
    id, app_name: display.toUpperCase().replace(/ /g, ''), status: 'active', display_name: display, description: `${display} app.`,
    logo_url: null, categories: [], action_count: 1, trigger_count: 0, agents: [],
  }
}

const SLACK_ASSIGNED: AgentAssignedTool = { id: 9, name: 'SLACK', description: 'Team chat.', provider: 'Composio', connected: false }

let apps: unknown[]

function answer(path: string): unknown {
  if (path.startsWith('/api/tools/connected')) return { apps, total: apps.length, needs_connecting: [] }
  if (path.startsWith('/api/tools/marketplace')) return { apps: [], total_apps: 0 }
  return null
}

function Host({ saved, agentTools }: { saved: readonly number[]; agentTools?: readonly AgentAssignedTool[] }) {
  const [ids, setIds] = useState<number[]>([...saved])
  const [open, setOpen] = useState(false)
  const onChange = useCallback((update: IdsUpdater) => setIds((prev) => update(prev)), [])
  return (
    <AgentToolsPicker selectedIds={ids} onChange={onChange} agentTools={agentTools} fold={{ savedIds: saved, opening: { open, onOpenChange: setOpen } }} />
  )
}

async function renderPicker(saved: readonly number[], agentTools?: readonly AgentAssignedTool[]) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  render(<Host saved={saved} agentTools={agentTools} />, { wrapper })
  await waitFor(() => expect(screen.getByTestId('picker-count')).toBeInTheDocument())
}

const card = () => screen.getByTestId('picker-other-apps')
const pressCard = () => fireEvent.click(within(card()).getByRole('button', { name: /^Other connected apps/ }))
const namesIn = (testId: string) => within(screen.getByTestId(testId)).getAllByTestId('picker-app').map((row) => row.getAttribute('data-app'))
const typeSearch = (value: string) => fireEvent.change(screen.getByLabelText(SEARCH_PLACEHOLDER), { target: { value } })

beforeEach(() => {
  apps = [app(1, 'Calendar'), app(2, 'Gmail'), app(3, 'HubSpot'), app(4, 'Notion')]
  api.get.mockImplementation(async (path: string) => answer(path))
})

afterEach(() => {
  cleanup()
  api.get.mockReset()
})

describe('the apps the agent has come first', () => {
  it('shows them and its apps that are not connected, and folds the rest with a count', async () => {
    await renderPicker([2, 9], [SLACK_ASSIGNED])
    expect(namesIn('tile-grid')).toEqual(['GMAIL', 'SLACK'])
    expect(screen.getByTestId('picker-count')).toHaveTextContent('2 on of 5')
    expect(within(card()).getByTestId('card-summary')).toHaveTextContent('3 not on')
    expect(screen.getByText('Calendar')).not.toBeVisible()
    pressCard()
    expect(namesIn('picker-others-grid')).toEqual(['CALENDAR', 'HUBSPOT', 'NOTION'])
    expect(screen.getByRole('checkbox', { name: 'Calendar' })).toBeVisible()
  })

  it('keeps a ticked app in its place, and says on the closed card that it waits for Save', async () => {
    await renderPicker([2])
    pressCard()
    fireEvent.click(screen.getByRole('checkbox', { name: 'Calendar' }))
    expect(namesIn('picker-others-grid')).toContain('CALENDAR')
    pressCard()
    expect(within(card()).getByTestId('card-summary')).toHaveTextContent('2 not on, 1 ticked and not saved')
    expect(within(card()).getByTestId('unsaved-chip')).toBeInTheDocument()
    expect(screen.getByTestId('picker-count')).toHaveTextContent('2 on of 4')
  })

  it('says so when the agent has none, and draws no card when it has them all', async () => {
    await renderPicker([])
    expect(screen.getByTestId('picker-none-ticked')).toHaveTextContent(NO_APP_TICKED)
    cleanup()
    await renderPicker([1, 2, 3, 4])
    expect(screen.queryByTestId('picker-other-apps')).toBeNull()
  })

  it('shows the first 12 the agent has and the first 24 of the rest, then more', async () => {
    apps = Array.from({ length: 50 }, (_, index) => app(index + 1, `App ${String(index + 1).padStart(2, '0')}`))
    await renderPicker(Array.from({ length: 14 }, (_, index) => index + 1))
    expect(namesIn('tile-grid')).toHaveLength(12)
    expect(namesIn('picker-others-grid')).toHaveLength(24)
    fireEvent.click(screen.getByRole('button', { name: 'Show more' }))
    expect(namesIn('tile-grid')).toHaveLength(14)
  })
})

describe('the search', () => {
  it('opens the closed card on a connected app that matches, and closes it again when the text goes', async () => {
    await renderPicker([2])
    typeSearch('hub')
    expect(namesIn('picker-others-grid')).toEqual(['HUBSPOT'])
    expect(screen.getByRole('checkbox', { name: 'HubSpot' })).toBeVisible()
    expect(namesIn('tile-grid')).toEqual(['GMAIL'])
    typeSearch('')
    expect(screen.getByText('HubSpot')).not.toBeVisible()
  })

  it('leaves the card closed for one letter, as the catalogue is not searched either', async () => {
    await renderPicker([2])
    typeSearch('h')
    expect(screen.getByText('HubSpot')).not.toBeVisible()
  })

  it('shows an app the agent has that was past the first rows', async () => {
    apps = Array.from({ length: 14 }, (_, index) => app(index + 1, `App ${String(index + 1).padStart(2, '0')}`))
    await renderPicker(apps.map((_, index) => index + 1))
    expect(screen.queryByText('App 14')).toBeNull()
    typeSearch('app 14')
    expect(screen.getByRole('checkbox', { name: 'App 14' })).toBeVisible()
  })
})
