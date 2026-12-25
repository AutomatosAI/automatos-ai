/**
 * A card of the Classic Playbook library shows a Playbook's last runs as dots and links to the latest one. Both read
 * the same run history, so a card asks the server for it once.
 */
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ listWorkflowRecipes: vi.fn(), getRecipeExecutions: vi.fn() }))

vi.mock('@/lib/api-client', () => ({ apiClient: api }))
vi.mock('next/navigation', () => ({ useRouter: () => ({ push: vi.fn(), replace: vi.fn() }) }))
vi.mock('sonner', () => ({ toast: Object.assign(vi.fn(), { error: vi.fn(), success: vi.fn() }) }))
vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => ({ data: {} }) }))
vi.mock('@/hooks/use-agent-api', () => ({ useAgents: () => ({ data: [] }) }))
vi.mock('@/components/workflows/playbook-dialogs', () => ({ PlaybookDialogs: () => null }))

import { PlaybooksTab } from '../playbooks-tab'

const playbook = (id: number) => ({ id, template_id: `playbook-${id}`, name: `Playbook ${id}`, steps: [] })

beforeEach(() => {
  api.listWorkflowRecipes.mockResolvedValue({ items: [playbook(1), playbook(2)] })
  api.getRecipeExecutions.mockResolvedValue({
    items: [{ execution_id: 'run-new', status: 'completed' }, { execution_id: 'run-old', status: 'failed' }],
  })
})
afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

describe.each(['grid', 'list'] as const)('the runs on a Playbook card (%s)', (viewMode) => {
  it('are asked for once per card, for the dots and the link together', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(<QueryClientProvider client={client}><PlaybooksTab viewMode={viewMode} /></QueryClientProvider>)

    await waitFor(() => expect(screen.getAllByRole('button', { name: 'View latest execution' })).toHaveLength(2))
    expect(screen.getAllByRole('button', { name: 'View run history' })).toHaveLength(2)
    expect(api.getRecipeExecutions.mock.calls.map(([id]) => id)).toEqual(['playbook-1', 'playbook-2'])
  })
})
