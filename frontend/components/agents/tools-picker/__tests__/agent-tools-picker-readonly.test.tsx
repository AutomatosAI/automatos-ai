/**
 * PRD-291 US-108 — the picker's read-only input: every tick box shows its state and is disabled, no
 * row is hidden, and a click changes nothing.
 */
import type { ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ get: vi.fn(), post: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('@/lib/auth-hooks', () => ({ useAuth: () => ({ isLoaded: true, isSignedIn: true }) }))
vi.mock('@/components/workspace-provider', () => ({
  useWorkspace: () => ({ workspace: { role: 'viewer' }, isLoading: false }),
}))

import { AgentToolsPicker } from '../agent-tools-picker'

const GMAIL = {
  id: 3, app_name: 'GMAIL', status: 'active', display_name: 'Gmail', description: 'Email by Google.',
  logo_url: null, categories: [], action_count: 1, trigger_count: 0, agents: [],
}

const FOLD = { savedIds: [3], opening: { open: false, onOpenChange: () => undefined } }

function renderPicker(readOnly: boolean, onChange = vi.fn()) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>
  render(<AgentToolsPicker selectedIds={[3]} onChange={onChange} fold={FOLD} readOnly={readOnly} />, { wrapper })
  return onChange
}

beforeEach(() => {
  api.get.mockImplementation(async (path: string) => (
    path.startsWith('/api/tools/connected') ? { apps: [GMAIL], total: 1, needs_connecting: [] } : null
  ))
})

afterEach(() => {
  cleanup()
  api.get.mockReset()
})

describe('AgentToolsPicker readOnly', () => {
  it('shows the ticked app, disables its tick box and ignores a click', async () => {
    const onChange = renderPicker(true)
    const box = await waitFor(() => screen.getByRole('checkbox', { name: 'Gmail' }))
    expect(box).toHaveAttribute('data-state', 'checked')
    expect(box).toBeDisabled()
    fireEvent.click(box)
    expect(onChange).not.toHaveBeenCalled()
  })

  it('leaves the tick box live without the prop', async () => {
    const onChange = renderPicker(false)
    const box = await waitFor(() => screen.getByRole('checkbox', { name: 'Gmail' }))
    expect(box).not.toBeDisabled()
    fireEvent.click(box)
    expect(onChange).toHaveBeenCalledTimes(1)
  })
})
