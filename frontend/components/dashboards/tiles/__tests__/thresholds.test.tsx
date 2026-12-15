import { fireEvent, render } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { CartesianChart } from '@/components/dashboards/tiles/chart-cartesian'
import { LiveSurface } from '@/components/dashboards/tiles/live-surface'
import { StatView, thresholdLevelOf } from '@/components/dashboards/tiles/stat-view'
import { PAGES_CATALOG_ID } from '@/lib/a2ui/catalog-id'
import { parseFeedState } from '@/lib/dashboards/parse-page'
import type { PageMessage } from '@/lib/dashboards/types'

describe('PRD-308 Wave 3 visual thresholds & alert status', () => {
  it('computes Stat threshold levels for higher-is-worse, inverted (lower-is-worse), lt/lte, and warn firing alerts', () => {
    expect(thresholdLevelOf(0.01, { warn: 0.05, critical: 0.1 }, null)).toBe('ok')
    expect(thresholdLevelOf(0.06, { warn: 0.05, critical: 0.1 }, null)).toBe('warn')
    expect(thresholdLevelOf(0.15, { warn: 0.05, critical: 0.1 }, null)).toBe('critical')
    expect(thresholdLevelOf(0.01, { warn: 0.05, critical: 0.1 }, 'firing')).toBe('critical')
    expect(thresholdLevelOf(0.01, { warn: 0.05, critical: 0.1 }, 'firing', 'gt', 'warn')).toBe('warn')
    expect(thresholdLevelOf(0.01, { warn: 0.05, critical: 0.1 }, 'pending')).toBe('warn')

    // Inverted Availability SLO thresholds (warn > critical)
    expect(thresholdLevelOf(99.99, { warn: 99.5, critical: 99.0 }, null)).toBe('ok')
    expect(thresholdLevelOf(99.2, { warn: 99.5, critical: 99.0 }, null)).toBe('warn')
    expect(thresholdLevelOf(95.0, { warn: 99.5, critical: 99.0 }, null)).toBe('critical')

    // Single-bound lt rule
    expect(thresholdLevelOf(99.5, { critical: 99.0 }, 'ok', 'lt', 'critical')).toBe('ok')
    expect(thresholdLevelOf(98.5, { critical: 99.0 }, 'ok', 'lt', 'critical')).toBe('critical')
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

  it('renders CartesianChart with Warn and Critical reference lines even when healthy data is below thresholds', () => {
    const { container } = render(
      <CartesianChart
        kind="line"
        width={420}
        series={[{ label: 'API', points: [{ x: '00:00', y: 0.01 }, { x: '00:05', y: 0.02 }] }]}
        thresholds={{ warn: 0.05, critical: 0.1 }}
      />,
    )
    expect(container.textContent).toContain('Warn')
    expect(container.textContent).toContain('Critical')
  })

  it('parses optional thresholds, alert_status, alert_op, and alert_severity in parseFeedState', () => {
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
      alert_op: 'gt',
      alert_severity: 'critical',
    })
    expect(parsed?.thresholds).toEqual({ warn: 0.05, critical: 0.1 })
    expect(parsed?.alert_status).toBe('firing')
    expect(parsed?.alert_op).toBe('gt')
    expect(parsed?.alert_severity).toBe('critical')
  })

  it('renders highlighted Investigate spike button in TileFrame chrome when firing and invokes handler', async () => {
    const onInvestigate = vi.fn()
    const msg: PageMessage = {
      version: '1.0',
      createSurface: {
        surfaceId: 'dashboard_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb',
        catalogId: PAGES_CATALOG_ID,
        components: [
          { id: 'root', component: 'Stack', children: ['err_stat'] },
          { id: 'err_stat', component: 'Stat', label: '5xx Rate', value: { '@path': '/feeds/err_rate/data/value' }, feed: 'err_rate' },
        ],
        dataModel: {
          feeds: {
            err_rate: {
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
            },
          },
        },
      },
    }
    const { findByRole } = render(
      <LiveSurface
        messages={[msg]}
        data={null}
        tile={{
          canManage: true,
          refreshing: false,
          changedIds: new Set<string>(),
          selectedId: null,
          onInvestigateSpike: onInvestigate,
        }}
      />,
    )
    const btn = await findByRole('button', { name: 'Investigate spike' })
    expect(btn.getAttribute('data-investigate-spike')).toBe('firing')
    fireEvent.click(btn)
    expect(onInvestigate).toHaveBeenCalledWith('err_rate')
  })

  it('hides Investigate spike in pick-tile mode and disables button while investigating', async () => {
    const onInvestigate = vi.fn()
    const onPickTile = vi.fn()
    const msg: PageMessage = {
      version: '1.0',
      createSurface: {
        surfaceId: 'dashboard_cccccccccccccccccccccccccccccccc',
        catalogId: PAGES_CATALOG_ID,
        components: [
          { id: 'root', component: 'Stack', children: ['err_stat'] },
          { id: 'err_stat', component: 'Stat', label: '5xx Rate', value: { '@path': '/feeds/err_rate/data/value' }, feed: 'err_rate' },
        ],
        dataModel: {
          feeds: {
            err_rate: {
              status: 'ok',
              source: { kind: 'datasource', connection_id: 'conn-1', engine: 'prometheus', name: 'Prom' },
              fetched_at: '2026-12-15T00:00:00Z',
              every: 10,
              error: null,
              data: { value: 0.9 },
              took_ms: 8,
              tried_at: '2026-12-15T00:00:00Z',
              describe: { asks: [], shows: 'Value.' },
              thresholds: { warn: 0.05, critical: 0.1 },
              alert_status: 'firing',
              alert_severity: 'critical',
            },
          },
        },
      },
    }
    const { rerender, queryByRole, findByRole } = render(
      <LiveSurface
        messages={[msg]}
        data={null}
        tile={{
          canManage: true,
          refreshing: false,
          changedIds: new Set<string>(),
          selectedId: null,
          onInvestigateSpike: onInvestigate,
          onPickTile,
        }}
      />,
    )
    expect(queryByRole('button', { name: 'Investigate spike' })).toBeNull()

    rerender(
      <LiveSurface
        messages={[msg]}
        data={null}
        tile={{
          canManage: true,
          refreshing: false,
          changedIds: new Set<string>(),
          selectedId: null,
          onInvestigateSpike: onInvestigate,
          investigatingFeed: 'err_rate',
        }}
      />,
    )
    const btn = await findByRole('button', { name: 'Investigate spike' })
    expect(btn).toBeDisabled()
  })
})
