/**
 * The performance service (`lib/performance-service.ts`) reads `GET /api/system/metrics`. That route answers
 * the host's figures to a system admin only: any other caller gets the same keys with every figure null.
 * With no figure, each reader shows its empty state (zeros, no rows, no alert) and never throws; the
 * connection alert is for a call that fails. With figures, it reads them as before.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({ getSystemMetrics: vi.fn(), getAgents: vi.fn() }))
vi.mock('@/lib/api-client', () => ({ apiClient: api }))

import { hasHostFigures, performanceService } from '@/lib/performance-service'

const NO_FIGURES = {
  timestamp: '2026-12-11T10:00:00',
  cpu: { count: null, usage_percent: null, average_usage: null },
  memory: { total: null, available: null, used: null, percent: null },
  swap: { total: null, used: null, percent: null },
  disk: { total: null, used: null, free: null, percent: null, usage_percent: null, read_bytes: null, write_bytes: null },
  network: { bytes_sent: null, bytes_recv: null, packets_sent: null, packets_recv: null },
  context_optimization: { tokens_saved: null, compression_ratio: null, total_optimizations: null, efficiency: null },
  learning: { total_memories: null },
}

const FIGURES = {
  ...NO_FIGURES,
  cpu: { count: 2, usage_percent: [20, 20], average_usage: 20 },
  memory: { total: 100, available: 60, used: 40, percent: 40 },
  disk: { ...NO_FIGURES.disk, total: 100, percent: 50, usage_percent: 50 },
}

const UNAVAILABLE_ALERT = {
  id: 'connection-error',
  type: 'error',
  title: 'Connection Error',
  description: 'Unable to fetch system metrics',
  severity: 'high',
  timestamp: 'Just now',
  component: 'System Monitor',
}

beforeEach(() => {
  vi.resetAllMocks()
  api.getAgents.mockResolvedValue([{ name: 'Analyst' }])
})

describe('an answer with no host figures', () => {
  beforeEach(() => {
    api.getSystemMetrics.mockResolvedValue(NO_FIGURES)
  })

  it('is told apart from one with figures', () => {
    expect(hasHostFigures(NO_FIGURES)).toBe(false)
    expect(hasHostFigures(FIGURES)).toBe(true)
  })

  it('gives the zero metrics the service gives when the call fails', async () => {
    await expect(performanceService.getPerformanceMetrics()).resolves.toEqual({
      systemUptime: 0, totalCost: 0, tokenUsage: 0, avgResponse: 0,
    })
  })

  it('gives no chart points, cost rows or utilization rows', async () => {
    await expect(performanceService.getSystemPerformanceData()).resolves.toEqual([])
    await expect(performanceService.getCostAnalysisData()).resolves.toEqual([])
    await expect(performanceService.getAgentUtilizationData()).resolves.toEqual([])
  })

  it('raises no alert: the answer arrived, and it has no figure to raise one from', async () => {
    await expect(performanceService.getSystemAlerts()).resolves.toEqual([])
  })
})

describe('a call that fails', () => {
  beforeEach(() => {
    api.getSystemMetrics.mockRejectedValue(new Error('no answer'))
  })

  it('still gives the connection alert', async () => {
    await expect(performanceService.getSystemAlerts()).resolves.toEqual([UNAVAILABLE_ALERT])
  })
})

describe('an answer with host figures', () => {
  beforeEach(() => {
    api.getSystemMetrics.mockResolvedValue(FIGURES)
  })

  it('reads the CPU and memory figures as before', async () => {
    await expect(performanceService.getPerformanceMetrics()).resolves.toEqual({
      systemUptime: 99.7, totalCost: 1000, tokenUsage: 200000, avgResponse: 1.3,
    })
  })

  it('builds its chart points, cost rows, utilization rows and alerts from them', async () => {
    await expect(performanceService.getSystemPerformanceData()).resolves.toHaveLength(6)
    await expect(performanceService.getCostAnalysisData()).resolves.toHaveLength(7)
    await expect(performanceService.getAgentUtilizationData()).resolves.toHaveLength(1)
    const alerts = await performanceService.getSystemAlerts()
    expect(alerts.map((alert) => alert.id)).toEqual(['performance-good'])
  })
})
