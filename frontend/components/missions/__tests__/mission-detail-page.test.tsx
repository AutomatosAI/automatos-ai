import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import type { MissionDetailResponse, TaskResponse } from '@/types/missions'

const missionQuery = vi.hoisted(() => ({
  data: undefined as MissionDetailResponse | undefined,
  isLoading: false,
  isError: false,
  error: null as Error | null,
  refetch: vi.fn(),
}))

const widthMock = vi.hoisted(() => ({ isMobile: false }))
const storeMock = vi.hoisted(() => ({
  selectedTaskId: null as string | null,
  setSelectedTaskId: vi.fn(),
}))

const nav = vi.hoisted(() => ({ push: vi.fn() }))
const saveMock = vi.hoisted(() => ({
  answer: {} as Record<string, unknown>,
}))
const toastMock = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }))

vi.mock('sonner', () => ({ toast: toastMock }))

vi.mock('next/navigation', () => ({
  useRouter: () => ({ push: nav.push }),
}))

vi.mock('@/hooks/use-below-width', () => ({
  useIsBelowWidth: () => widthMock.isMobile,
}))

vi.mock('@/stores/mission-store', () => ({
  useMissionStore: () => storeMock,
}))

vi.mock('@/hooks/use-missions-api', () => ({
  useMission: () => missionQuery,
  usePauseMission: () => ({ mutate: vi.fn(), isLoading: false }),
  useResumeMission: () => ({ mutate: vi.fn(), isLoading: false }),
  useCancelMission: () => ({ mutate: vi.fn(), isLoading: false }),
  useApproveMission: () => ({ mutate: vi.fn(), isLoading: false }),
  useRejectMission: () => ({ mutate: vi.fn(), isLoading: false }),
  useSaveAsRoutine: () => ({
    mutate: (_vars: unknown, options: { onSuccess: (data: unknown) => void }) => options.onSuccess(saveMock.answer),
    isLoading: false,
  }),
  useReplanMission: () => ({ mutate: vi.fn(), isLoading: false }),
  useRerunMission: () => ({ mutate: vi.fn(), isLoading: false }),
  useUpdateMissionSettings: () => ({ mutate: vi.fn(), isLoading: false }),
}))

vi.mock('@/components/ui/resizable', () => ({
  ResizablePanelGroup: ({ children }: { children?: ReactNode }) => (
    <div data-testid="resizable-panel-group">{children}</div>
  ),
  ResizablePanel: ({ children }: { children?: ReactNode }) => <div>{children}</div>,
  ResizableHandle: () => <div data-testid="resizable-handle" />,
}))

vi.mock('../mission-dag-canvas', () => ({
  MissionDAGCanvas: ({ onTaskSelect }: { onTaskSelect: (id: string) => void }) => (
    <div data-testid="mission-dag-canvas">
      <button type="button" onClick={() => onTaskSelect('task-1')}>
        Select Task 1
      </button>
    </div>
  ),
}))

vi.mock('../mission-results-panel', () => ({
  MissionResultsPanel: () => <div data-testid="mission-results-panel">Results Content</div>,
}))

vi.mock('../mission-activity-feed', () => ({
  MissionActivityFeed: () => <div data-testid="mission-activity-feed">Activity Content</div>,
}))

vi.mock('../mission-deliverables-panel', () => ({
  MissionDeliverablesPanel: () => <div data-testid="mission-deliverables-panel">Deliverables Content</div>,
}))

vi.mock('../mission-field-panel', () => ({
  MissionFieldPanel: () => <div data-testid="mission-field-panel">Field Content</div>,
}))

import { MissionDetailPage } from '../mission-detail-page'

const SAMPLE_TASK: TaskResponse = {
  id: 'task-1',
  mission_id: 'mission-123',
  title: 'Draft market summary',
  description: 'Summarize findings',
  state: 'completed',
  sequence_number: 1,
  assigned_agent_id: 7,
  agent_role: 'Researcher',
  output_excerpt: 'Summary ready',
  failure_reason_code: null,
  failure_detail: null,
  tokens_used: 1200,
  attempt_number: 1,
  started_at: '2026-12-01T10:00:00Z',
  completed_at: '2026-12-01T10:05:00Z',
  dependencies: [],
} as unknown as TaskResponse

const SAMPLE_MISSION: MissionDetailResponse = {
  id: 'mission-123',
  goal: 'Compile quarterly report',
  state: 'completed',
  config: null,
  tasks: [SAMPLE_TASK],
  recent_events: [],
  tokens_used: 1200,
  token_budget_estimate: 5000,
  max_concurrent: 2,
  stop_detail: null,
} as unknown as MissionDetailResponse

beforeEach(() => {
  missionQuery.data = SAMPLE_MISSION
  missionQuery.isLoading = false
  missionQuery.isError = false
  missionQuery.error = null
  missionQuery.refetch.mockReset()
  widthMock.isMobile = false
  storeMock.selectedTaskId = null
  storeMock.setSelectedTaskId.mockReset()
})

afterEach(() => {
  cleanup()
})

describe('MissionDetailPage error states and mobile layout', () => {
  it('renders ErrorState with retry and Back to Missions when useMission fails', () => {
    missionQuery.data = undefined
    missionQuery.isError = true
    missionQuery.error = new Error('Network unreachable')

    render(<MissionDetailPage missionId="mission-123" />)

    expect(screen.getByRole('alert')).toBeInTheDocument()
    expect(screen.getByText('Unable to load mission')).toBeInTheDocument()
    expect(screen.getByText('Network unreachable')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /Back to Missions/i })).toHaveAttribute(
      'href',
      '/assignments?tab=missions',
    )

    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(missionQuery.refetch).toHaveBeenCalledTimes(1)
  })

  it('keeps the loaded mission on screen when a background poll fails', () => {
    missionQuery.isError = true
    missionQuery.error = new Error('Bad gateway')

    render(<MissionDetailPage missionId="mission-123" />)

    expect(screen.queryByText('Unable to load mission')).not.toBeInTheDocument()
    expect(screen.getByTestId('resizable-panel-group')).toBeInTheDocument()
  })

  it('renders ErrorState when loading finishes without a mission', () => {
    missionQuery.data = undefined
    missionQuery.isLoading = false
    missionQuery.isError = false

    render(<MissionDetailPage missionId="mission-404" />)

    expect(screen.getByRole('alert')).toBeInTheDocument()
    expect(screen.getByText('Mission not found')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(missionQuery.refetch).toHaveBeenCalledTimes(1)
  })

  it('renders mobile view switcher below md without ResizablePanelGroup', () => {
    widthMock.isMobile = true

    render(<MissionDetailPage missionId="mission-123" />)

    expect(screen.getByTestId('mission-mobile-layout')).toBeInTheDocument()
    expect(screen.queryByTestId('resizable-panel-group')).not.toBeInTheDocument()
    expect(screen.getByTestId('mission-dag-canvas')).toBeInTheDocument()

    // Switch mobile pane to Results & Details
    fireEvent.click(screen.getByRole('tab', { name: 'Results & Details' }))
    expect(screen.getByTestId('mission-results-panel')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Deliverables' }))
    expect(screen.getByTestId('mission-deliverables-panel')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Field' }))
    expect(screen.getByTestId('mission-field-panel')).toBeInTheDocument()
  })

  it('opens TaskInspector in a full-width Sheet dialog on mobile', () => {
    widthMock.isMobile = true
    storeMock.selectedTaskId = 'task-1'

    render(<MissionDetailPage missionId="mission-123" />)

    expect(screen.getByRole('dialog')).toBeInTheDocument()
    expect(screen.getByText('Summarize findings')).toBeInTheDocument()
  })

  it('preserves ResizablePanelGroup on desktop viewports', () => {
    widthMock.isMobile = false

    render(<MissionDetailPage missionId="mission-123" />)

    expect(screen.getByTestId('resizable-panel-group')).toBeInTheDocument()
    expect(screen.queryByTestId('mission-mobile-layout')).not.toBeInTheDocument()
  })
})

function saveAsPlaybook() {
  fireEvent.click(screen.getByRole('button', { name: 'Save as Playbook' }))
  fireEvent.change(screen.getByLabelText('Name'), { target: { value: 'Weekly' } })
  fireEvent.click(screen.getByRole('button', { name: 'Save Playbook' }))
}

const SAVED = { template_id: 'mission-weekly', playbook_id: 42, name: 'Weekly', task_count: 1, steps_without_agent: [] }

describe('saving a Mission as a Playbook', () => {
  beforeEach(() => {
    saveMock.answer = SAVED
    toastMock.success.mockReset()
    nav.push.mockReset()
  })

  it('says it was saved and links to the Playbook', () => {
    render(<MissionDetailPage missionId="mission-123" />)
    saveAsPlaybook()

    expect(toastMock.success).toHaveBeenCalledTimes(1)
    const [message, options] = toastMock.success.mock.calls[0]
    expect(message).toBe('Playbook "Weekly" saved with 1 step')
    expect(options.action.label).toBe('Open Playbook')
    options.action.onClick()
    expect(nav.push).toHaveBeenCalledWith('/assignments?tab=playbooks&id=42')
  })

  it('names the steps left without an agent', () => {
    saveMock.answer = { ...SAVED, task_count: 4, steps_without_agent: [2, 3] }
    render(<MissionDetailPage missionId="mission-123" />)
    saveAsPlaybook()

    const [, options] = toastMock.success.mock.calls[0]
    expect(options.description).toBe('Steps 2 and 3 have no agent. Choose one for each before you run it.')
  })
})
