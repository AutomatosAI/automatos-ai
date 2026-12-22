/**
 * PRD-291 §4.9a, US-405 and US-406 — the picker on the agent page's wide Tools tab. jsdom has no layout, so these
 * read structure, classes and inline styles: the apps (and the search's matches) are tiles in the shared tile grid
 * that fill the width, with no viewport breakpoint class anywhere in the picker; a tile's name may shrink and wrap
 * while its source badge cannot shrink, and the head wraps so the badge goes under the name; the search box's
 * magnifier is lifted above the box, which otherwise painted over it. Rendered for real over an apiClient double,
 * as agent-tools-picker.test.tsx.
 */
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
import type { AgentAssignedTool } from '../agent-tool'
import { NOT_CONNECTED, SEARCH_PLACEHOLDER } from '../picker-copy'

const VIEWPORT_BREAKPOINT = /^(?:sm|md|lg|xl|2xl):/
const SMALL_TILES = 'repeat(auto-fill, minmax(min(100%, 15rem), 1fr))'
const MEDIUM_TILES = 'repeat(auto-fill, minmax(min(100%, 20rem), 1fr))'

function app(id: number, name: string, display: string) {
  return {
    id, app_name: name, status: 'active', display_name: display, description: `${display} for the team.`,
    logo_url: null, categories: [], action_count: 1, trigger_count: 0, agents: [],
  }
}

const APPS = [
  app(1, 'COMPOSIO_SEARCH', 'Composio Search'),
  app(2, 'GOOGLECALENDAR', 'Google Calendar'),
  app(3, 'HUBSPOT', 'HubSpot'),
]
const NOTION = { id: 100, app_name: 'NOTION', display_name: 'Notion', description: 'Docs and wikis.', categories: [] }
const SLACK_ASSIGNED: AgentAssignedTool = { id: 9, name: 'SLACK', description: 'Team chat.', provider: 'Composio', connected: false }

/** Every app is the agent's here, so all of them are in the first grid. */
const ALL_HAD = { savedIds: [1, 2, 3, 9], opening: { open: false, onOpenChange: () => undefined } }

function answer(path: string): unknown {
  const url = new URL(path, 'http://core.test')
  if (url.pathname === '/api/tools/connected') return { apps: APPS, total: APPS.length, needs_connecting: [] }
  if (url.pathname === '/api/tools/marketplace') return { apps: [NOTION], total_apps: 1 }
  return null
}

function renderPicker(wide: boolean) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  return render(
    <AgentToolsPicker selectedIds={[1, 9]} onChange={() => undefined} fold={ALL_HAD} agentTools={[SLACK_ASSIGNED]} wide={wide} />,
    { wrapper },
  )
}

async function row(name: string): Promise<HTMLElement> {
  return waitFor(() => {
    const found = screen.queryAllByTestId('picker-app').find((element) => element.getAttribute('data-app') === name)
    if (!found) throw new Error(`no row for ${name}`)
    return found
  })
}

function classesOf(element: Element): readonly string[] {
  return (element.getAttribute('class') ?? '').split(/\s+/).filter(Boolean)
}

/** Every viewport breakpoint class on the element or under it. */
function breakpointClasses(root: Element): readonly string[] {
  return [root, ...Array.from(root.querySelectorAll('*'))].flatMap((element) => classesOf(element).filter((c) => VIEWPORT_BREAKPOINT.test(c)))
}

beforeEach(() => {
  api.get.mockImplementation(async (path: string) => answer(path))
})

afterEach(() => {
  cleanup()
  api.get.mockReset()
  api.post.mockReset()
})

describe('the apps as tiles that fill the width (§4.9a)', () => {
  it('wide: every app is a tile of the shared grid at the smallest tile size, with no viewport breakpoint', async () => {
    renderPicker(true)
    await row('HUBSPOT')
    const grid = screen.getByTestId('tile-grid')
    expect(grid.style.gridTemplateColumns).toBe(SMALL_TILES)
    const names = within(grid).getAllByTestId('picker-app').map((element) => element.getAttribute('data-app'))
    expect(names).toEqual(['COMPOSIO_SEARCH', 'GOOGLECALENDAR', 'HUBSPOT', 'SLACK'])
    expect(breakpointClasses(screen.getByTestId('agent-tools-picker'))).toEqual([])
  })

  it('not wide: the same grid at the medium tile size', async () => {
    renderPicker(false)
    await row('HUBSPOT')
    expect(screen.getByTestId('tile-grid').style.gridTemplateColumns).toBe(MEDIUM_TILES)
  })

  it("the search's matches are tiles of the same size, with no viewport breakpoint", async () => {
    renderPicker(true)
    await row('HUBSPOT')
    fireEvent.change(screen.getByLabelText(SEARCH_PLACEHOLDER), { target: { value: 'no' } })
    const matches = await screen.findByTestId('picker-matches')
    expect(matches).toHaveClass('grid')
    expect(matches.style.gridTemplateColumns).toBe(SMALL_TILES)
    expect(within(matches).getByText('Notion')).toBeInTheDocument()
    expect(breakpointClasses(screen.getByTestId('agent-tools-picker'))).toEqual([])
  })
})

describe('the source badge stays inside its tile (US-405)', () => {
  it.each([
    ['COMPOSIO_SEARCH', 'Composio Search', 'Composio'],
    ['GOOGLECALENDAR', 'Google Calendar', 'Composio'],
    ['SLACK', 'SLACK', NOT_CONNECTED],
  ])('%s: the name shrinks and wraps, the badge does not shrink, and the head wraps', async (name, display, badgeText) => {
    renderPicker(true)
    const tile = await row(name)
    const head = within(tile).getByTestId('picker-app-head')
    const nameBox = within(tile).getByTestId('picker-app-name')
    const badge = within(tile).getByTestId('picker-app-badge')

    expect(head).toHaveClass('flex', 'flex-wrap', 'min-w-0')
    expect(nameBox).toHaveClass('min-w-0')
    const nameText = within(nameBox).getByText(display)
    expect(nameText).toHaveClass('min-w-0', 'break-words', 'leading-snug')
    expect(nameText).not.toHaveClass('truncate')
    expect(badge).toHaveTextContent(badgeText)
    expect(badge).toHaveClass('shrink-0', 'max-w-full')
    expect(head.contains(badge)).toBe(true)
    expect(nameBox.contains(badge)).toBe(false)
  })

  it('every box between the tile and its name can shrink, so none is sized by the name', async () => {
    renderPicker(true)
    const tile = await row('COMPOSIO_SEARCH')
    expect(tile).toHaveClass('min-w-0')
    let element: HTMLElement | null = within(tile).getByTestId('picker-app-head')
    while (element && element !== tile) {
      expect(classesOf(element)).toContain('min-w-0')
      element = element.parentElement
    }
  })
})

describe('the magnifier in "Search apps to connect" (US-406)', () => {
  it('is drawn above the box, beside the input in the same positioned wrapper, and lets clicks through', async () => {
    renderPicker(true)
    const input = screen.getByLabelText(SEARCH_PLACEHOLDER)
    const icon = screen.getByTestId('picker-search-icon')
    expect(icon).toHaveClass('absolute', 'z-10', 'pointer-events-none')
    expect(icon).toHaveAttribute('aria-hidden', 'true')
    expect(icon.parentElement).toBe(input.parentElement)
    expect(input.parentElement).toHaveClass('relative')
    expect(input).toHaveClass('pl-9')
    await row('HUBSPOT')
  })
})
