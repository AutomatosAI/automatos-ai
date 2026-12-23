/**
 * PRD-300 dashboards review (LV-7) — a "no data" alert (label `alert_kind: no_data`) shows ALERT_NO_DATA, not
 * "firing"; a threshold alert and a resolved "no data" alert keep their own status.
 */
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { ALERT_NO_DATA } from '@/lib/dashboards/labels'
import type { WorkspaceAlert } from '@/lib/dashboards/types'

import { WorkspaceAlertCard } from '../workspace-alert-card'

function alertOf(status: string, labels: Readonly<Record<string, unknown>>): WorkspaceAlert {
  return {
    id: 7, fingerprint: 'fp-7', alertname: 'dashboard_feed_err_rate_no_data', severity: 'warning', status,
    service: 'err_rate', instance: null, labels, annotations: { summary: 'No data: the source failed 3 times.' },
    starts_at: '2026-12-22T10:00:00Z', ends_at: null, generator_url: null,
    created_at: '2026-12-22T10:00:00Z', updated_at: null, resolved_at: null,
  }
}

afterEach(() => cleanup())

describe('WorkspaceAlertCard, no data (LV-7)', () => {
  it('says No data for a firing no-data alert', () => {
    render(<ul><WorkspaceAlertCard alert={alertOf('firing', { alert_kind: 'no_data', dashboard_id: 'dash-1' })} /></ul>)
    expect(screen.getByTestId('alert-status-pill')).toHaveTextContent(ALERT_NO_DATA)
  })

  it('keeps firing for a threshold alert and resolved for a no-data alert that cleared', () => {
    render(<ul><WorkspaceAlertCard alert={alertOf('firing', { dashboard_id: 'dash-1' })} /></ul>)
    expect(screen.getByTestId('alert-status-pill')).toHaveTextContent('firing')
    cleanup()
    render(<ul><WorkspaceAlertCard alert={alertOf('resolved', { alert_kind: 'no_data' })} /></ul>)
    expect(screen.getByTestId('alert-status-pill')).toHaveTextContent('resolved')
  })
})
