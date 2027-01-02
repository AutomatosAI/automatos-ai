import { describe, it, expect, vi, beforeEach } from 'vitest'
import { render, screen, fireEvent, waitFor } from '@testing-library/react'

import { PdlcTrajectoriesPanel } from '../pdlc-trajectories-panel'
import { ExportAtifButton } from '@/components/trajectories/export-atif-button'
import * as api from '@/lib/api/trajectories'

vi.mock('sonner', () => ({
  toast: {
    success: vi.fn(),
    error: vi.fn(),
  },
}))

const SAMPLE_LIST: api.TrajectoryListResponse = {
  count: 1,
  items: [
    {
      id: '11111111-1111-4111-8111-111111111111',
      workspace_id: '22222222-2222-4222-8222-222222222222',
      source_kind: 'imported_cli',
      source_id: null,
      source_runtime: 'claude-code',
      status: 'interrupted',
      title: 'Auth refactor crash',
      otel_trace_id: null,
      trajectory_sha256: 'a'.repeat(64),
      step_count: 4,
      action_count: 6,
      failed_action_count: 2,
      canonical_action_count: 5,
      input_tokens: 1200,
      output_tokens: 300,
      estimated_cost_usd: 0.0145,
      interrupted_actions: [{ action_id: 'act-1', name: 'pytest', kind: 'shell' }],
      pii_redacted: true,
      created_at: '2027-01-02T12:00:00Z',
      expires_at: '2027-04-02T12:00:00Z',
    },
  ],
}

const SAMPLE_ANALYTICS: api.TrajectoryAnalyticsResponse = {
  engine: 'duckdb',
  summary: {
    total_trajectories: 1,
    scanned_files: 1,
    scanned_bytes: 2048,
    truncated: false,
    total_actions: 6,
    failed_actions: 2,
    overall_failure_rate: 0.3333,
    interrupted_trajectories: 1,
  },
  by_runtime: [
    {
      source_runtime: 'claude-code',
      trajectory_count: 1,
      completed_count: 0,
      interrupted_count: 1,
      failed_count: 0,
      total_actions: 6,
      failed_actions: 2,
      failure_rate: 0.3333,
      input_tokens: 1200,
      output_tokens: 300,
      estimated_cost_usd: 0.0145,
    },
  ],
  by_canonical_action: [
    { kind: 'shell', total_calls: 4, failed_calls: 2, failure_rate: 0.5 },
  ],
  crashed_hotspots: [
    { source_runtime: 'claude-code', action_name: 'pytest', occurrences: 1 },
  ],
  token_cost_rollup: {
    total_input_tokens: 1200,
    total_output_tokens: 300,
    total_cost_usd: 0.0145,
    parent_trajectories: 1,
    subagent_trajectories: 0,
  },
}

describe('PdlcTrajectoriesPanel', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
    vi.spyOn(api, 'listTrajectories').mockResolvedValue(SAMPLE_LIST)
    vi.spyOn(api, 'getTrajectoryAnalytics').mockResolvedValue(SAMPLE_ANALYTICS)
  })

  it('renders DuckDB analytics summary, runtime breakdown, and interrupted-action chips', async () => {
    render(<PdlcTrajectoriesPanel />)

    expect(await screen.findByText('Engine: duckdb')).toBeTruthy()
    expect(screen.getByText('33.3%')).toBeTruthy()
    expect(screen.getByText('Auth refactor crash')).toBeTruthy()
    expect(screen.getByText('pytest')).toBeTruthy()
  })

  it('extracts HARNESS compound learnings when clicking Extract Learnings', async () => {
    const extractSpy = vi.spyOn(api, 'extractTrajectoryLearnings').mockResolvedValue({
      trajectory_id: SAMPLE_LIST.items[0].id,
      proposals: [
        {
          fingerprint: 'fp-1',
          kind: 'pitfall',
          title: 'Guard pytest sandbox timeout',
          statement: 'Set bounded timeouts for pytest.',
          target_artifact: 'workspace_memory/trajectory-claude-code.md',
          decision: 'ACCEPT',
          reason_code: 'accepted_verified',
          explanation: 'ok',
          learning_id: 'learn-1',
        },
      ],
      persisted_learning_ids: ['learn-1'],
    })

    render(<PdlcTrajectoriesPanel />)
    const btn = await screen.findByRole('button', { name: /Extract Learnings/i })
    fireEvent.click(btn)

    await waitFor(() => {
      expect(extractSpy).toHaveBeenCalledWith(SAMPLE_LIST.items[0].id)
    })
    expect(await screen.findByText('Guard pytest sandbox timeout')).toBeTruthy()
  })

  it('supports ExportAtifButton for both mission and pdlc-change kinds', async () => {
    const missionSpy = vi.spyOn(api, 'downloadMissionTrajectory').mockResolvedValue(undefined)
    const pdlcSpy = vi.spyOn(api, 'downloadPdlcChangeTrajectory').mockResolvedValue(undefined)

    render(
      <div>
        <ExportAtifButton kind="mission" targetId="m-123" />
        <ExportAtifButton kind="pdlc-change" targetId="run-456" />
      </div>,
    )

    const buttons = screen.getAllByRole('button', { name: /Export ATIF v2\.0/i })
    fireEvent.click(buttons[0])
    fireEvent.click(buttons[1])

    await waitFor(() => {
      expect(missionSpy).toHaveBeenCalledWith('m-123')
      expect(pdlcSpy).toHaveBeenCalledWith('run-456')
    })
  })
})
