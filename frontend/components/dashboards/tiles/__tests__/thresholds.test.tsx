import { render } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { ChartView } from '@/components/dashboards/tiles/chart-view'
import { StatView, thresholdLevelOf } from '@/components/dashboards/tiles/stat-view'
import { parseFeedState } from '@/lib/dashboards/parse-page'

describe('PRD-308 Wave 3 visual thresholds & alert status', () => {
  it('computes Stat threshold levels from alertStatus and numeric thresholds', () => {
    expect(thresholdLevelOf(0.01, { warn: 0.05, critical: 0.1 }, null)).toBe('ok')
    expect(thresholdLevelOf(0.06, { warn: 0.05, critical: 0.1 }, null)).toBe('warn')
    expect(thresholdLevelOf(0.15, { warn: 0.05, critical: 0.1 }, null)).toBe('critical')
    expect(thresholdLevelOf(0.01, { warn: 0.05, critical: 0.1 }, 'firing')).toBe('critical')
    expect(thresholdLevelOf(0.01, { warn: 0.05, critical: 0.1 }, 'pending')).toBe('warn')
  })

  it('renders accessible threshold badges on StatView with theme tokens', () => {
    const { container, rerender } = render(
      <StatView value={0.07} thresholds={{ warn: 0.05, critical: 0.1 }} showsFigures={true} />,
    )
    const warnBadge = container.querySelector('[data-threshold-level="warn"]')
    expect(warnBadge).not.toBeNull()
    expect(warnBadge?.textContent).toBe('Warning')
    expect(warnBadge?.className).toContain('text-warning-ink')

    rerender(
      <StatView value={0.2} thresholds={{ warn: 0.05, critical: 0.1 }} alertStatus="firing" showsFigures={true} />,
    )
    const critBadge = container.querySelector('[data-threshold-level="critical"]')
    expect(critBadge).not.toBeNull()
    expect(critBadge?.textContent).toBe('Critical')
    expect(critBadge?.className).toContain('text-destructive')
  })

  it('renders ChartView cleanly with warn and critical thresholds', () => {
    const { container } = render(
      <ChartView
        label="5xx Rate"
        kind="line"
        series={[{ label: 'API', points: [{ x: '00:00', y: 0.02 }, { x: '00:05', y: 0.12 }] }]}
        thresholds={{ warn: 0.05, critical: 0.1 }}
        showsFigures={true}
      />,
    )
    expect(container.querySelector('[role="img"]')).not.toBeNull()
  })

  it('parses optional thresholds and alert_status in parseFeedState', () => {
    const parsed = parseFeedState({
      status: 'ok',
      source: { kind: 'datasource', connection_id: 'conn-1', engine: 'prometheus', name: 'Prom' },
      fetched_at: '2026-12-15T00:00:00Z',
      every: 10,
      error: null,
      data: { value: 0.25 },
      took_ms: 8,
      tried_at: '2026-12-15T00:00:00Z',
      describe: { asks: [], shows: 'Value.' },
      thresholds: { warn: 0.05, critical: 0.1 },
      alert_status: 'firing',
    })
    expect(parsed?.thresholds).toEqual({ warn: 0.05, critical: 0.1 })
    expect(parsed?.alert_status).toBe('firing')
  })
})
