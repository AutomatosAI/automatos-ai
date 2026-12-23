import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { render, screen, fireEvent, waitFor, cleanup } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ReactNode } from 'react'

const mocks = vi.hoisted(() => ({
  push: vi.fn(),
  useWorkflowPlaybooks: vi.fn(),
  executeMutateAsync: vi.fn(),
  refetch: vi.fn(),
  dialogProps: { current: null as any },
}))

vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: mocks.push, replace: vi.fn() }),
}))

vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => false }))
vi.mock('@/hooks/use-mobile', () => ({ useIsMobile: () => false }))
vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => ({ data: {} }) }))
vi.mock('@/hooks/use-agent-api', () => ({
  useAgents: () => ({ data: [{ id: 1, name: 'Changelog Agent' }] }),
}))

vi.mock('@/hooks/use-playbook-api', () => ({
  playbookKeys: {
    all: ['workflow-recipes'] as const,
    lists: () => ['workflow-recipes', 'list'] as const,
  },
  useWorkflowPlaybooks: (params: unknown) => mocks.useWorkflowPlaybooks(params),
  useRecordPlaybookUsage: () => ({ mutateAsync: vi.fn() }),
  useExecutePlaybook: () => ({ mutateAsync: mocks.executeMutateAsync }),
  usePlaybookExecutions: () => ({ data: { items: [] } }),
}))

vi.mock('@/components/workflows/playbook-dialogs', () => ({
  PlaybookDialogs: (props: any) => {
    mocks.dialogProps.current = props
    const kind = props.dialog.state.kind
    return <div data-testid="playbook-dialog-state" data-kind={kind} />
  },
}))

vi.mock('@/components/workflows/playbook-run-dots', () => ({
  PlaybookRunDots: () => <div data-testid="run-dots" />,
}))

vi.mock('@/components/theme-host/placement-slot', () => ({
  PAGE_HEADER_ART_SLOT: 'page-header.art@1',
  PAGE_HEADER_MASCOT_SLOT: 'page-header.mascot@1',
  EMPTY_STATE_MASCOT_SLOT: 'empty-state.mascot@1',
  usePlacementBase: () => 'classic',
  PlacementSlot: () => null,
}))

import { PlaybooksPanel } from '@/components/playbooks/PlaybooksPanel'

const SAMPLE_PLAYBOOK = {
  id: 10,
  template_id: 'recipe-release-notes',
  name: 'Release Notes Generator',
  description: 'Aggregates merged PRs into customer-ready release notes.',
  marketplace_category: 'Engineering',
  is_system: false,
  quality_score: 0.94,
  use_count: 38,
  steps: [
    { step_id: 's1', order: 1, prompt_template: 'Gather PRs', agent_id: 1 },
    { step_id: 's2', order: 2, prompt_template: 'Draft notes', agent_id: 1 },
  ],
}

function renderPanel(queryClient?: QueryClient) {
  const client = queryClient ?? new QueryClient({
    defaultOptions: { queries: { retry: false } },
  })
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>{children}</QueryClientProvider>
  )
  return { client, ...render(<PlaybooksPanel />, { wrapper }) }
}

beforeEach(() => {
  localStorage.clear()
  mocks.push.mockClear()
  mocks.executeMutateAsync.mockReset()
  mocks.refetch.mockReset()
  mocks.useWorkflowPlaybooks.mockReset()
  mocks.useWorkflowPlaybooks.mockReturnValue({
    data: { items: [SAMPLE_PLAYBOOK] },
    isLoading: false,
    error: null,
    refetch: mocks.refetch,
  })
})

afterEach(() => {
  cleanup()
})

describe('PlaybooksPanel header and controls', () => {
  it('renders PageHeader, SearchInput, ViewToggle, and omits mining controls', () => {
    renderPanel()
    expect(screen.getByText('Assignments · reusable steps')).toBeInTheDocument()
    expect(screen.getByTestId('page-title')).toHaveTextContent(/^Playbooks$/)
    expect(screen.getByRole('button', { name: /refresh/i })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /new playbook/i })).toBeInTheDocument()
    expect(screen.getByPlaceholderText('Search playbooks...')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Grid view' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'List view' })).toBeInTheDocument()
    expect(screen.queryByPlaceholderText('Min support')).toBeNull()
    expect(screen.queryByPlaceholderText('Top K')).toBeNull()
    expect(screen.queryByPlaceholderText('Name prefix')).toBeNull()
    expect(screen.queryByRole('button', { name: /^mine$/i })).toBeNull()
  })

  it('invalidates playbook list queries when clicking Refresh', () => {
    const { client } = renderPanel()
    const invalidateSpy = vi.spyOn(client, 'invalidateQueries')
    fireEvent.click(screen.getByRole('button', { name: /refresh/i }))
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: ['workflow-recipes', 'list'] })
  })
})

describe('PlaybooksPanel search and view mode', () => {
  it('passes search query to useWorkflowPlaybooks and renders empty state on zero matches', () => {
    mocks.useWorkflowPlaybooks.mockImplementation((params: { search?: string }) => ({
      data: { items: params?.search ? [] : [SAMPLE_PLAYBOOK] },
      isLoading: false,
      error: null,
      refetch: mocks.refetch,
    }))
    renderPanel()
    expect(screen.getByText('Release Notes Generator')).toBeInTheDocument()
    fireEvent.change(screen.getByPlaceholderText('Search playbooks...'), {
      target: { value: 'nonexistent' },
    })
    expect(mocks.useWorkflowPlaybooks).toHaveBeenLastCalledWith({
      search: 'nonexistent',
      limit: 100,
    })
    expect(screen.getByText('No playbooks found')).toBeInTheDocument()
  })

  it('switches between grid and list views via ViewToggle', () => {
    renderPanel()
    expect(screen.getByText('Quality Score')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'List view' }))
    expect(screen.queryByText('Quality Score')).toBeNull()
    expect(screen.getByText('2 Steps')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Grid view' }))
    expect(screen.getByText('Quality Score')).toBeInTheDocument()
  })
})

describe('PlaybooksPanel execution and dialogs', () => {
  it('runs a playbook via useExecutePlaybook and navigates to execution view', async () => {
    mocks.executeMutateAsync.mockResolvedValue({ recipe_execution_id: 'exec-42' })
    renderPanel()
    fireEvent.click(screen.getByRole('button', { name: /run/i }))
    await waitFor(() => {
      expect(mocks.executeMutateAsync).toHaveBeenCalledWith({
        playbookId: 'recipe-release-notes',
      })
    })
    expect(mocks.push).toHaveBeenCalledWith(
      '/activity/execution?id=exec-42&recipeId=recipe-release-notes'
    )
  })

  it('opens create, details, edit, and delete dialogs through PlaybookDialogs', () => {
    renderPanel()
    fireEvent.click(screen.getByRole('button', { name: /new playbook/i }))
    expect(screen.getByTestId('playbook-dialog-state')).toHaveAttribute('data-kind', 'create')

    fireEvent.click(screen.getByRole('button', { name: 'Details' }))
    expect(screen.getByTestId('playbook-dialog-state')).toHaveAttribute('data-kind', 'view')

    fireEvent.click(screen.getByTitle('Edit'))
    expect(screen.getByTestId('playbook-dialog-state')).toHaveAttribute('data-kind', 'edit')

    fireEvent.click(screen.getByTitle('Delete'))
    expect(screen.getByTestId('playbook-dialog-state')).toHaveAttribute('data-kind', 'delete')
  })
})
