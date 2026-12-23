/**
 * PRD-300 US-209 — the apiClient methods for dashboards: each calls its literal path under `/api/dashboards` (the
 * route-contract check reads only api-client.ts) with its method and body, and reads its answer through
 * lib/dashboards/parse.ts, throwing one plain sentence when the answer is off its shape.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'

import { apiClient } from '@/lib/api-client'
import { UNREADABLE_ALERTS, UNREADABLE_DASHBOARD, UNREADABLE_REFRESH } from '@/lib/dashboards/labels'
import { DASHBOARD_ID, WORKED_DOCUMENT, changeAnswer, readAnswer } from '@/lib/dashboards/__tests__/fixtures'

const BASE = `/api/dashboards/${DASHBOARD_ID}`

function answering(value: unknown) {
  return vi.spyOn(apiClient, 'request').mockResolvedValue(value)
}

function calls(spy: ReturnType<typeof answering>): readonly unknown[][] {
  return spy.mock.calls.map((call) => [call[0], call[1]?.method ?? 'GET', call[1]?.body ?? null])
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe('reading', () => {
  it('reads the list, a dashboard, its figures, the catalogue, the sources and the starters', async () => {
    const spy = answering({ dashboards: [] })
    await expect(apiClient.listDashboards()).resolves.toEqual([])
    spy.mockResolvedValue(readAnswer(42))
    await expect(apiClient.getDashboard(DASHBOARD_ID)).resolves.toMatchObject({ refreshed_at: '2026-12-10T21:02:00Z' })
    spy.mockResolvedValue({ messages: [], refreshed_at: null })
    await expect(apiClient.getDashboardData(DASHBOARD_ID)).resolves.toEqual({ messages: [], refreshed_at: null, feeds: {} })
    spy.mockResolvedValue({ starters: [] })
    await expect(apiClient.getDashboardStarters()).resolves.toEqual([])
    spy.mockResolvedValue({ versions: [] })
    await expect(apiClient.listDashboardVersions(DASHBOARD_ID)).resolves.toEqual([])
    expect(spy.mock.calls.map((call) => call[0])).toEqual([
      '/api/dashboards', BASE, `${BASE}/data`, '/api/dashboards/starters', `${BASE}/versions`,
    ])
  })

  it('asks for one app sources on the query string, supports datasource params, and compares against a named version', async () => {
    const spy = answering({ automatos: [], modules: [], apps: [], tools: { available: true, reason: null }, app: null })
    await apiClient.getDashboardSources()
    await apiClient.getDashboardSources('SHOP')
    await apiClient.getDashboardSources({ app: 'SHOP', datasource: 'ds-1' })
    expect(spy.mock.calls.map((call) => call[0])).toEqual([
      '/api/dashboards/sources',
      '/api/dashboards/sources?app=SHOP',
      '/api/dashboards/sources?app=SHOP&datasource=ds-1',
    ])
    spy.mockResolvedValue({ left: {}, right: {}, changes: [] })
    await expect(apiClient.compareDashboard(DASHBOARD_ID, 'waiting')).rejects.toThrow()
    expect(spy.mock.calls[3][0]).toBe(`${BASE}/compare?against=waiting`)
  })

  it('lists workspace alerts with filters and throws UNREADABLE_ALERTS on bad shape', async () => {
    const spy = answering({ alerts: [], count: 0, total: 0, firing: 0 })
    await expect(apiClient.listWorkspaceAlerts({ status: 'firing', severity: 'warning', limit: 25 })).resolves.toEqual({
      alerts: [], count: 0, total: 0, firing: 0,
    })
    expect(spy.mock.calls[0][0]).toBe('/api/workspaces/current/alerts?status=firing&severity=warning&limit=25')
    await apiClient.listWorkspaceAlerts({ limit: 100, offset: 100 })
    expect(spy.mock.calls[1][0]).toBe('/api/workspaces/current/alerts?limit=100&offset=100')
    spy.mockResolvedValue({ alerts: [], count: 0 })  // an answer without the whole's counts is refused
    await expect(apiClient.listWorkspaceAlerts()).rejects.toThrow(UNREADABLE_ALERTS)
    spy.mockResolvedValue({ bad: true })
    await expect(apiClient.listWorkspaceAlerts()).rejects.toThrow(UNREADABLE_ALERTS)
  })

  it('throws one sentence for an answer off its shape', async () => {
    answering({ ...readAnswer(), catalogue: 'other' })
    await expect(apiClient.getDashboard(DASHBOARD_ID)).rejects.toThrow(UNREADABLE_DASHBOARD)
  })

  it('refuses an id that is no path segment', async () => {
    answering(readAnswer())
    await expect(apiClient.getDashboard('..')).rejects.toThrow()
  })
})

describe('writing', () => {
  it('names the version a save or a going back was made from', async () => {
    const spy = answering(changeAnswer())
    await apiClient.saveDashboardVersion(DASHBOARD_ID, WORKED_DOCUMENT, undefined, 'v-3')
    await apiClient.restoreDashboardVersion(DASHBOARD_ID, 'v1', 'Back', 'v-3')
    expect(calls(spy)).toEqual([
      [`${BASE}/version`, 'PUT', JSON.stringify({ document: WORKED_DOCUMENT, base_version: 'v-3' })],
      [`${BASE}/versions/v1/restore`, 'POST', JSON.stringify({ note: 'Back', base_version: 'v-3' })],
    ])
  })

  it('makes, changes, saves, restores, decides and deletes with the methods and bodies the routes take', async () => {
    const spy = answering(changeAnswer())
    await apiClient.makeDashboard({ title: 'Orders', document: WORKED_DOCUMENT, made_by_auto: true })
    await apiClient.changeDashboard(DASHBOARD_ID, { audience: 'managers' })
    await apiClient.saveDashboardVersion(DASHBOARD_ID, WORKED_DOCUMENT, 'Weekly')
    await apiClient.restoreDashboardVersion(DASHBOARD_ID, 'v1')
    await apiClient.decideDashboardVersion(DASHBOARD_ID, 'v2', 'approve')
    await apiClient.decideDashboardVersion(DASHBOARD_ID, 'v2', 'refuse')
    spy.mockResolvedValue({ deleted: DASHBOARD_ID, versions: 2 })
    await apiClient.deleteDashboard(DASHBOARD_ID)
    expect(calls(spy)).toEqual([
      ['/api/dashboards', 'POST', JSON.stringify({ title: 'Orders', document: WORKED_DOCUMENT, made_by_auto: true })],
      [BASE, 'PATCH', JSON.stringify({ audience: 'managers' })],
      [`${BASE}/version`, 'PUT', JSON.stringify({ document: WORKED_DOCUMENT, note: 'Weekly' })],
      [`${BASE}/versions/v1/restore`, 'POST', JSON.stringify({})],
      [`${BASE}/versions/v2/approve`, 'POST', null],
      [`${BASE}/versions/v2/refuse`, 'POST', null],
      [BASE, 'DELETE', null],
    ])
  })

  it('refreshes, tries a feed and drafts', async () => {
    const spy = answering({ dashboard: DASHBOARD_ID, feeds: ['orders'], next_tick_seconds: 20 })
    await expect(apiClient.refreshDashboard(DASHBOARD_ID)).resolves.toEqual({
      dashboard: DASHBOARD_ID, feeds: ['orders'], next_tick_seconds: 20,
    })
    spy.mockResolvedValue({ status: 'ok', data: null, outline: null, error: null, took_ms: 5, keys_hidden: false })
    await apiClient.tryDashboardFeed({ source: { kind: 'automatos', read: 'board.stats' } })
    spy.mockResolvedValue({ document: WORKED_DOCUMENT, messages: [WORKED_DOCUMENT] })
    await apiClient.draftDashboard(WORKED_DOCUMENT, DASHBOARD_ID)
    expect(calls(spy)).toEqual([
      [`${BASE}/refresh`, 'POST', null],
      ['/api/dashboards/feeds/try', 'POST', JSON.stringify({ feed: { source: { kind: 'automatos', read: 'board.stats' } } })],
      ['/api/dashboards/draft', 'POST', JSON.stringify({ document: WORKED_DOCUMENT, dashboard_id: DASHBOARD_ID })],
    ])
  })

  it('throws one sentence for a refresh answer off its shape', async () => {
    answering({ dashboard: DASHBOARD_ID })
    await expect(apiClient.refreshDashboard(DASHBOARD_ID)).rejects.toThrow(UNREADABLE_REFRESH)
  })
})
