/**
 * Studio's sidebar is drawn anew by every page. The list of workspaces its switcher offers is kept between pages, and
 * read again only when it is old or a switch was refused.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const request = vi.hoisted(() => vi.fn())
const switchWorkspace = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({ apiClient: { request } }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspaceOptional: () => ({ workspace: { id: 'ws-1', name: 'Harbour' }, switchWorkspace, refreshWorkspace: vi.fn() }),
}))

import { WorkspaceSwitcher } from '../workspace-switcher'

const WORKSPACES = [
  { id: 'ws-1', name: 'Harbour', role: 'owner' },
  { id: 'ws-2', name: 'Lighthouse', role: 'editor' },
]

let client: QueryClient

/** One page: its own sidebar, over the app's one query client. */
function openPage() {
  return render(
    <QueryClientProvider client={client}>
      <WorkspaceSwitcher workspaceName="Harbour" workspaceMark="H" collapsed={false} />
    </QueryClientProvider>,
  )
}

beforeEach(() => {
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  request.mockReset().mockResolvedValue({ workspaces: WORKSPACES })
  switchWorkspace.mockReset()
})
afterEach(cleanup)

describe('the workspaces the switcher offers', () => {
  it('are read once over several pages', async () => {
    const first = openPage()
    await screen.findByTestId('workspace-switcher-trigger')
    first.unmount()

    openPage()
    expect(screen.getByTestId('workspace-switcher-trigger')).toBeInTheDocument()
    expect(request).toHaveBeenCalledTimes(1)
    expect(request).toHaveBeenCalledWith('/api/workspaces')
  })

  it('are read again when a switch is refused', async () => {
    switchWorkspace.mockResolvedValue(false)
    openPage()
    fireEvent.click(await screen.findByTestId('workspace-switcher-trigger'))
    fireEvent.click(screen.getByTestId('workspace-option-ws-2'))
    expect(await screen.findByRole('alert')).toHaveTextContent('Could not switch workspace.')
    await waitFor(() => expect(request).toHaveBeenCalledTimes(2))
  })
})
