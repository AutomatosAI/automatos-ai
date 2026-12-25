/** PRD-320 US-301: an admin sees each group, who is in it and when it was last read. Nobody else asks for it. */
import { render, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import { EnterpriseGroups } from '@/components/team/enterprise-groups'
import { EnterpriseSessionContext, type EnterpriseSession } from '@/lib/enterprise/session-context'

const HOUR = 3_600_000
const ago = (hours: number) => new Date(Date.now() - hours * HOUR).toISOString()
const FOUND = {
  read: true,
  groups: [
    { name: 'Release managers', provider: 'https://idp.example.test', counts: true, people: [1, 2] },
    { name: 'Release managers', provider: 'https://old.example.test', counts: false, people: [1] },
  ],
  people: [
    { user_id: 1, name: 'Ada', email: 'ada@example.test', read_at: ago(3), sent: true },
    { user_id: 2, name: null, email: 'grace@example.test', read_at: ago(5), sent: true },
    { user_id: 3, name: 'Lin', email: 'lin@example.test', read_at: null, sent: null },
    { user_id: 4, name: 'Sam', email: 'sam@example.test', read_at: ago(1), sent: false },
  ],
}

function draw(role: string) {
  const session = {
    status: 'signed-in', workspaceId: 'ws-1', signOut: async () => {},
    who: { workspaces: [{ id: 'ws-1', name: 'Research', role }], person: { system_role: 'user' } },
  } as unknown as EnterpriseSession
  return render(<EnterpriseSessionContext.Provider value={session}><EnterpriseGroups workspaceId="ws-1" /></EnterpriseSessionContext.Provider>)
}

describe('the groups on the Team page', () => {
  beforeEach(() => vi.clearAllMocks())

  it('shows who is in each group, and when that was read', async () => {
    api.get.mockResolvedValue(FOUND)
    draw('admin')
    const [now, earlier] = await screen.findAllByRole('heading', { name: 'Release managers' })
    expect(api.get).toHaveBeenCalledWith('/api/workspaces/ws-1/team/groups')
    expect(now.closest('li')).toHaveTextContent(/Ada · read 3h ago.*grace@example\.test · read 5h ago/)
    expect(earlier.closest('li')).toHaveTextContent('From an earlier provider, https://old.example.test. It does not count for approvals.')
    expect(within(earlier.closest('li') as HTMLElement).queryByText(/read/)).toBeNull()
  })

  it('names those whose groups are not known, and says why', async () => {
    api.get.mockResolvedValue(FOUND)
    draw('owner')
    expect(await screen.findByText('Not signed in since groups are read, so in none: Lin.')).toBeInTheDocument()
    expect(screen.getByText('The provider sent no groups at the last sign-in of Sam.')).toBeInTheDocument()
  })

  it('shows nothing when the install reads no groups', async () => {
    api.get.mockResolvedValue({ read: false, groups: [], people: [] })
    const { container } = draw('admin')
    await waitFor(() => expect(api.get).toHaveBeenCalled())
    expect(container).toBeEmptyDOMElement()
  })

  it('says so when they cannot be loaded', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    api.get.mockRejectedValue(new Error('gone'))
    draw('admin')
    expect(await screen.findByRole('alert')).toHaveTextContent('The groups could not be loaded')
  })

  it('asks for nothing for anybody but an admin', () => {
    const { container } = draw('editor')
    expect(api.get).not.toHaveBeenCalled()
    expect(container).toBeEmptyDOMElement()
  })
})
