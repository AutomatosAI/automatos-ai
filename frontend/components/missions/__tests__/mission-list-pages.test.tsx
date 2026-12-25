/**
 * The Classic Missions list reaches every Mission of the workspace: its filters ask the server, the rows come a page at
 * a time, and a search looks through the Missions that are not on the page. The server here pages as the real one does
 * (orchestrator/api/missions.py): one state, 20 rows unless asked for more, 100 at most, newest first.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

interface Row { id: string; goal: string; state: string; created_at: string; display_state: null }

const server = vi.hoisted(() => ({ rows: [] as Row[], asked: [] as URLSearchParams[], refuses: (_asked: URLSearchParams): boolean => false }))

vi.mock('@/lib/api-client', () => {
  const request = async (address: string) => {
    const asked = new URL(address, 'http://app.test').searchParams
    server.asked.push(asked)
    if (server.refuses(asked)) throw new Error('The server did not answer')
    const state = asked.get('state')
    const limit = Math.min(Number(asked.get('limit') ?? 20), 100)
    const offset = Number(asked.get('offset') ?? 0)
    const found = server.rows
      .filter((row) => !state || row.state === state)
      .sort((a, b) => b.created_at.localeCompare(a.created_at))
    return { missions: found.slice(offset, offset + limit), total: found.length, limit, offset }
  }
  return { apiClient: { request }, default: { request } }
})
vi.mock('@/components/workspace-provider', () => ({ useWorkspace: () => ({ canEdit: true }) }))
vi.mock('../create-mission-modal', () => ({ CreateMissionModal: () => null }))
vi.mock('../mission-card', () => ({
  MissionCard: ({ mission }: { mission: { goal: string } }) => <div data-testid="mission">{mission.goal}</div>,
}))

import { MissionList } from '../mission-list'

const FIRST_DAY = Date.UTC(2026, 0, 1)
const DAY_MS = 24 * 60 * 60 * 1000

/** A Mission made on that day of the year. */
function mission(day: number, goal: string, state = 'completed'): Row {
  return { id: `m-${goal}`, goal, state, created_at: new Date(FIRST_DAY + day * DAY_MS).toISOString(), display_state: null }
}

const finished = (count: number) => Array.from({ length: count }, (_, index) => mission(index + 10, `Finished ${index}`))

function open() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(<QueryClientProvider client={client}><MissionList /></QueryClientProvider>)
}

const pick = (filter: string) => fireEvent.click(screen.getByRole('button', { name: filter }))
const type = (text: string) => fireEvent.change(screen.getByPlaceholderText('Search missions...'), { target: { value: text } })
const goals = () => screen.queryAllByTestId('mission').map((card) => card.textContent)
const more = () => screen.queryByRole('button', { name: 'Show more' })

beforeEach(() => {
  server.rows = []
  server.asked = []
  server.refuses = () => false
})
afterEach(cleanup)

describe('a filter of the Missions list', () => {
  it('Needs Review holds an old Mission that waits, however many newer ones there are', async () => {
    server.rows = [mission(1, 'Waits for a yes', 'awaiting_approval'), mission(2, 'Waits for a person', 'awaiting_human'), ...finished(120)]
    open()
    await screen.findByText('Finished 119')

    pick('Needs Review')

    expect(await screen.findByText('Waits for a yes')).toBeInTheDocument()
    expect(goals()).toEqual(['Waits for a person', 'Waits for a yes'])
  })

  it('Paused asks the server for paused Missions only, and Active leaves them out', async () => {
    server.rows = [mission(1, 'Plan the launch', 'running'), mission(2, 'Stopped for now', 'paused')]
    open()
    await screen.findByText('Plan the launch')
    server.asked = []

    pick('Paused')
    expect(await screen.findByText('Stopped for now')).toBeInTheDocument()
    expect(server.asked.map((asked) => asked.get('state'))).toEqual(['paused'])

    pick('Active')
    expect(await screen.findByText('Plan the launch')).toBeInTheDocument()
    expect(screen.queryByText('Stopped for now')).toBeNull()
  })
})

describe('more Missions than one page', () => {
  it('come a page at a time, down to the first', async () => {
    server.rows = finished(120)
    open()

    expect(await screen.findByText('50 of 120 shown')).toBeInTheDocument()
    fireEvent.click(more() as HTMLElement)
    expect(await screen.findByText('100 of 120 shown')).toBeInTheDocument()
    fireEvent.click(more() as HTMLElement)

    expect(await screen.findByText('Finished 0')).toBeInTheDocument()
    expect(goals()).toHaveLength(120)
    expect(more()).toBeNull()
  })

  it('offers no more when the page holds them all', async () => {
    server.rows = finished(3)
    open()

    expect(await screen.findByText('Finished 0')).toBeInTheDocument()
    expect(more()).toBeNull()
  })
})

describe('a search', () => {
  it('finds a Mission that is not on the page', async () => {
    server.rows = [mission(1, 'Close the books'), ...finished(230)]
    open()
    await screen.findByText('Finished 229')

    type('the BOOKS')

    expect(screen.queryByText('No missions match')).toBeNull()
    expect(await screen.findByText('Close the books')).toBeInTheDocument()
    expect(goals()).toEqual(['Close the books'])
  })

  it('says that nothing matches only once it has looked through all of them', async () => {
    server.rows = finished(120)
    open()
    await screen.findByText('Finished 119')

    type('nowhere')

    expect(screen.queryByText('No missions match')).toBeNull()
    expect(await screen.findByText('No missions match')).toBeInTheDocument()
  })

  it('says so when the older ones could not be read, and never that nothing matches', async () => {
    server.rows = finished(120)
    server.refuses = (asked) => asked.get('limit') === '100'
    open()
    await screen.findByText('Finished 119')

    type('nowhere')

    expect(await screen.findByText('Missions did not load')).toBeInTheDocument()
    expect(screen.queryByText('No missions match')).toBeNull()
  })
})

describe('a list that could not be read', () => {
  it('says so, and asks again on the button', async () => {
    server.rows = finished(2)
    server.refuses = () => true
    open()
    expect(await screen.findByRole('alert')).toHaveTextContent('Missions did not load')
    expect(screen.queryByText(/No missions/)).toBeNull()

    server.refuses = () => false
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))

    expect(await screen.findByText('Finished 1')).toBeInTheDocument()
    expect(screen.queryByRole('alert')).toBeNull()
  })
})
