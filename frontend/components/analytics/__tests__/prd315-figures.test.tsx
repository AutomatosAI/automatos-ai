/**
 * PRD-315 3.2, 3.3, 3.5, 3.7 and 2.7: what the Analytics page draws.
 * - a read that failed is a dash with a plain sentence and Retry; a zero that was read is a zero;
 * - a figure for a period names it; Missions and Playbook runs are apart;
 * - documents are called what they are, and say what they leave out;
 * - a heartbeat is named after its agent, never by its number;
 * - with nothing to show, Channels and Heartbeat are one card with the button that fills them.
 */
import type { ReactNode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'

type Read = { data?: unknown; isLoading?: boolean; isError?: boolean }
const reads = vi.hoisted(() => ({ current: {} as Record<string, Read>, refetch: vi.fn() }))

vi.mock('@/hooks/use-unified-analytics', () => {
  const read = (name: string) => () => ({ isLoading: false, isError: false, refetch: reads.refetch, ...reads.current[name] })
  return {
    useAnalyticsOverview: read('overview'),
    usePlanUsage: read('plan'),
    useRecommendations: read('recommendations'),
    useHeartbeatActivity: read('heartbeats'),
    useChannelActivity: read('channels'),
    useAgentAnalytics: read('agents'),
    useWorkflowAnalytics: read('workflows'),
    useDocumentAnalyticsUnified: read('documents'),
    useMoreDocuments: (first: unknown[]) => ({ documents: first, hasMore: false, busy: false, readMore: vi.fn() }),
    useCostAnalyticsUnified: read('costs'),
    useDailyCostByModel: read('daily'),
    useCostProjections: read('projections'),
    useModelComparison: read('comparison'),
    useOpenRouterCredits: read('credits'),
    useAdminDashboard: read('dashboard'),
    useAdminWorkspaceAnalytics: read('workspaces'),
    useAdminCostAnalytics: read('adminCosts'),
    useComposioApps: read('apps'),
    useComposioActions: read('actions'),
    useComposioAgentTools: read('agentTools'),
    useComposioExecStats: read('execStats'),
    useComposioPerformance: read('performance'),
    useComposioDailyVolume: read('dailyVolume'),
    useComposioRecentExecs: read('recentExecs'),
    useComposioErrors: read('toolErrors'),
  }
})
vi.mock('@/hooks/use-system-config-api', () => ({ useSystemIcons: () => ({ data: {} }) }))
vi.mock('@/hooks/use-studio-theme', () => ({ useIsStudio: () => true }))
vi.mock('@/contexts/role-context', () => ({ useSystemRole: () => ({ isSuperAdmin: true }) }))
vi.mock('@/lib/api-client', () => ({ apiClient: { request: vi.fn() }, getAdminWorkspaceOverride: () => null }))
vi.mock('next/link', () => ({
  default: ({ children, href, ...rest }: { children: ReactNode; href: string }) => <a href={href} {...rest}>{children}</a>,
}))

import { AnalyticsAdmin } from '../analytics-admin'
import { AnalyticsAgents } from '../analytics-agents'
import { AnalyticsComposio } from '../analytics-composio'
import { AnalyticsCosts } from '../analytics-costs'
import { AnalyticsDocuments } from '../analytics-documents'
import { AnalyticsPlanUsage } from '../analytics-plan-usage'
import { AnalyticsRecommendations } from '../analytics-recommendations'
import { AnalyticsWorkflows } from '../analytics-workflows'
import { AnalyticsOverview } from '../analytics-overview'
import { ChannelActivity } from '../channel-activity'
import { HeartbeatActivity, heartbeatGroups } from '../heartbeat-activity'
import { MissionStats, PlaybookStats, missionDuration } from '../mission-stats'
import { OverviewStats } from '../overview-stats'

const NONE_FAILED = { agents: false, spend: false, projection: false, documents: false, missions: false }
const OVERVIEW = {
  failed: NONE_FAILED,
  someFailed: false,
  agents: { total: 0, active: 0 },
  missions: { total: 14, finished: 10, completed: 9, successRate: 90, avgDurationMinutes: 12 },
  documents: { total: 1942, storageBytes: 0, storageMb: 0, agentOutputs: 12 },
  cost: { currentPeriod: 0, projectedMonthly: 0, changePercent: null, meteredCost: 0, requests: 0, providers: [] },
}
type OverviewData = Parameters<typeof OverviewStats>[0]['overview']
type MissionsData = Parameters<typeof MissionStats>[0]['data']

const overviewWith = (changes: Record<string, unknown>) => ({ ...OVERVIEW, ...changes }) as unknown as OverviewData
/** One figure's cell, found by its label. */
const cell = (label: string | RegExp) => screen.getByText(label).closest('.cell') as HTMLElement
const valueOf = (label: string | RegExp) => cell(label).querySelector('.v')?.textContent

beforeEach(() => {
  reads.current = {}
  reads.refetch.mockReset()
})
afterEach(cleanup)

describe('the Overview figures', () => {
  it('name the period of the Missions, and give their one success rate', () => {
    render(<OverviewStats overview={overviewWith({})} days={7} loading={false} />)
    expect(valueOf('Missions · last 7 days')).toBe('14')
    expect(cell('Missions · last 7 days')).toHaveTextContent('90% success rate')
  })

  it('call the documents what they are, and say how many are left out', () => {
    render(<OverviewStats overview={overviewWith({})} days={7} loading={false} />)
    expect(valueOf('Documents you added')).toBe('1942')
    expect(screen.getByText(/Not counting 12 agent outputs/)).toBeInTheDocument()
    expect(screen.queryByText('Documents')).toBeNull()
  })

  it('show a zero that was read as a zero', () => {
    render(<OverviewStats overview={overviewWith({})} days={7} loading={false} />)
    expect(valueOf('Agents')).toBe('0')
    expect(valueOf('LLM Cost')).toBe('$0.00')
  })

  it('show a dash for each read that failed, and no zero in its place', () => {
    const failed = { ...NONE_FAILED, agents: true, spend: true, missions: true, documents: true }
    render(<OverviewStats overview={overviewWith({ failed, someFailed: true })} days={7} loading={false} />)
    for (const label of ['Agents', 'LLM Cost', 'Missions · last 7 days', 'Documents you added']) {
      expect(valueOf(label)).toBe('—')
    }
  })

  it('say nothing under a figure while it loads', () => {
    render(<OverviewStats overview={undefined} days={7} loading />)
    expect(screen.queryByText(/success rate|none finished|projected/)).toBeNull()
  })
})

describe('a tab whose figures could not be read', () => {
  it.each([
    ['Agent figures', () => <AnalyticsAgents days={30} />],
    ['Mission figures', () => <AnalyticsWorkflows days={30} />],
    ['Document figures', () => <AnalyticsDocuments days={30} />],
    ['Spend figures', () => <AnalyticsCosts days={30} />],
    ['Platform figures', () => <AnalyticsAdmin days={30} />],
  ])('says "%s did not load", shows no figure, and asks again on Retry', (what, tab) => {
    reads.current = { agents: { isError: true }, workflows: { isError: true }, documents: { isError: true }, costs: { isError: true }, dashboard: { isError: true }, workspaces: { isError: true } }
    const { container } = render(tab())
    expect(screen.getByRole('alert')).toHaveTextContent(`${what} did not load`)
    expect(container).not.toHaveTextContent('$0')
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(reads.refetch).toHaveBeenCalled()
  })

  it('says so on Tools & Integrations when nothing answered', () => {
    const names = ['apps', 'actions', 'agentTools', 'execStats', 'performance', 'dailyVolume', 'recentExecs', 'toolErrors']
    reads.current = Object.fromEntries(names.map((name) => [name, { isError: true }]))
    render(<AnalyticsComposio days={30} />)
    expect(screen.getByRole('alert')).toHaveTextContent('Tool figures did not load')
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(reads.refetch).toHaveBeenCalledTimes(names.length)
  })

  it('shows a dash for the apps on Tools & Integrations when only they failed', () => {
    reads.current = { apps: { isError: true }, actions: { data: [] }, agentTools: { data: [] }, execStats: { data: { total_executions: 0 } } }
    render(<AnalyticsComposio days={30} />)
    expect(valueOf('Active Integrations')).toBe('—')
    expect(screen.queryByText('No Composio apps connected yet')).toBeNull()
    expect(screen.getByText('No tool executions recorded yet')).toBeInTheDocument()
    expect(screen.getByText('Some figures could not be read. They show a dash.')).toBeInTheDocument()
  })
})

describe('the Documents tab (3.3)', () => {
  const ROW = { id: 1, name: 'Prices.pdf', type: 'pdf', size: 10, uploaded: null, lastAccessed: null, ragQueries: 0, status: 'completed', tags: [] }
  const tab = (over: Record<string, unknown>) => ({
    documents: {
      data: {
        failed: { totals: false, documents: false, usage: false }, someFailed: false,
        figures: { total: 1942, storageBytes: 0, storageMb: 12.4, agentOutputs: 1 },
        documents: [ROW], ragQueries: 0, usage: null, neverAccessed: 1, ...over,
      },
    },
  })

  it('counts every document people added, not the rows it was handed, and says what it leaves out', () => {
    reads.current = tab({})
    render(<AnalyticsDocuments days={30} />)
    expect(valueOf('Documents you added')).toBe('1942')
    expect(screen.getByText(/Not counting 1 agent output$/)).toBeInTheDocument()
    expect(cell('Never Accessed')).toHaveTextContent('Of the latest 1')
  })

  it('keeps its table, with a dash for the totals, when only they failed', () => {
    reads.current = tab({
      failed: { totals: true, documents: false, usage: false }, someFailed: true,
      figures: { total: 0, storageBytes: 0, storageMb: 0, agentOutputs: 0 },
    })
    render(<AnalyticsDocuments days={30} />)
    expect(valueOf('Documents you added')).toBe('—')
    expect(valueOf('Storage Used')).toBe('—')
    expect(screen.getByText('Prices.pdf')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Retry' })).toBeInTheDocument()
  })
})

describe('Plan Usage and Recommendations', () => {
  const usage = {
    missions: { label: 'Missions', used: 0, limit: null },
    documents: { label: 'Documents you added', used: null, limit: null, note: 'Not counting 12 agent outputs' },
  }

  it('show a dash for what could not be read, a zero for what was, and Retry', () => {
    const onRetry = vi.fn()
    render(<AnalyticsPlanUsage data={{ planName: 'Pilot', planTier: 'pilot', someFailed: true, usage }} isLoading={false} onRetry={onRetry} />)
    expect(screen.getByText('Documents you added').parentElement).toHaveTextContent('—')
    expect(screen.getByText('Missions').parentElement).toHaveTextContent('Missions0')
    expect(screen.getByText('Not counting 12 agent outputs')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(onRetry).toHaveBeenCalledTimes(1)
  })

  it('say when they did not load, rather than nothing at all', () => {
    render(
      <>
        <AnalyticsPlanUsage data={undefined} isLoading={false} onRetry={vi.fn()} />
        <AnalyticsRecommendations recommendations={[]} isLoading={false} failed onRetry={vi.fn()} />
      </>,
    )
    expect(screen.getByText('Plan usage did not load')).toBeInTheDocument()
    expect(screen.getByText('Recommendations did not load')).toBeInTheDocument()
    expect(screen.queryByText('No insights yet')).toBeNull()
  })
})

describe('the Missions tab', () => {
  const data = {
    failed: { missionStats: false, playbookStats: false },
    missions: OVERVIEW.missions,
    recipeSummary: { totalRecipes: 12, totalExecutions: 340, avgQualityScore: 0.8, avgSuccessRate: 95 },
  } as unknown as MissionsData

  it('counts Missions for the period, and Playbook runs apart, for all time', () => {
    render(<><MissionStats data={data} days={30} /><PlaybookStats data={data} /></>)
    expect(cell('Missions')).toHaveTextContent('14last 30 days')
    expect(cell('Completed')).toHaveTextContent('of 10 finished')
    expect(valueOf('Success Rate')).toBe('90%')
    expect(cell('Playbook Runs')).toHaveTextContent('340all time')
  })

  it.each([[null, '—'], [0.5, '30 s'], [12.4, '12 min'], [150, '2.5 h']])('says a duration of %s minutes as %s', (minutes, words) => {
    expect(missionDuration(minutes)).toBe(words)
  })
})

describe('Heartbeat Activity (2.7)', () => {
  const beat = (over: Record<string, unknown>) => ({
    source_type: 'agent', source_id: '42', source_name: 'Nova', status: 'success', created_at: '2026-12-01T10:00:00Z', ...over,
  })
  const counts = { total: 3, tokens: 0, successes: 3, errors: 0 }

  it('names each agent, and never shows a number in its place', () => {
    reads.current = { heartbeats: { data: { ...counts, recent: [beat({}), beat({ source_id: '43', source_name: null })] } } }
    render(<HeartbeatActivity />)
    expect(screen.getByText('Nova')).toBeInTheDocument()
    expect(screen.getByText('Deleted agent')).toBeInTheDocument()
    expect(screen.queryByText(/42|43/)).toBeNull()
  })

  it('puts runs in a row of one agent on one line, red when any of them failed', () => {
    const groups = heartbeatGroups([beat({}), beat({ status: 'error' }), beat({ source_id: '43', source_name: 'Otto' }), beat({})])
    expect(groups.map(({ name, count, allOk }) => [name, count, allOk])).toEqual([['Nova', 2, false], ['Otto', 1, true], ['Nova', 1, true]])
  })

  it('with none, is one card whose button opens the heartbeat setting', () => {
    reads.current = { heartbeats: { data: { total: 0, tokens: 0, successes: 0, errors: 0, recent: [] } } }
    render(<HeartbeatActivity />)
    expect(screen.getByText('No heartbeats today or yesterday')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Set up a heartbeat' }).getAttribute('href')).toContain('/settings/auto')
    expect(screen.queryByText('0')).toBeNull()
  })

  it('that could not be read, says so', () => {
    reads.current = { heartbeats: { isError: true } }
    render(<HeartbeatActivity />)
    expect(screen.getByRole('alert')).toHaveTextContent('Heartbeat figures did not load')
  })
})

describe('Channel Activity (3.7)', () => {
  it('with no messages, is one card whose button connects a channel', () => {
    reads.current = { channels: { data: { web: 0 } } }
    render(<ChannelActivity />)
    expect(screen.getByText('No channel messages yet')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Connect a channel' }).getAttribute('href')).toContain('channels')
    expect(screen.queryByText('0')).toBeNull()
  })

  it('with some, shows every channel, the empty ones as 0', () => {
    reads.current = { channels: { data: { web: 3 } } }
    render(<ChannelActivity />)
    expect(within(screen.getByText('web').parentElement as HTMLElement).getByText('3')).toBeInTheDocument()
    expect(within(screen.getByText('slack').parentElement as HTMLElement).getByText('0')).toBeInTheDocument()
  })

  it('that could not be read, says so and asks again', () => {
    reads.current = { channels: { isError: true } }
    render(<ChannelActivity />)
    expect(screen.getByRole('alert')).toHaveTextContent('Channel messages did not load')
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(reads.refetch).toHaveBeenCalledTimes(1)
  })
})

describe('the Overview tab', () => {
  it('says so when no figure could be read, and keeps its other cards', () => {
    reads.current = { overview: { isError: true }, channels: { data: { web: 3 } }, heartbeats: { data: { total: 0, tokens: 0, successes: 0, errors: 0, recent: [] } } }
    render(<AnalyticsOverview days={30} />)
    expect(screen.getByText('Workspace figures did not load')).toBeInTheDocument()
    expect(screen.getByText('Channel Activity')).toBeInTheDocument()
  })
})
