/**
 * PRD-300 US-209 — the history, the catalogue, the sources and a trial, each read by its parser.
 */
import { describe, expect, it } from 'vitest'

import { parseCatalogue, parseComparison, parseSources, parseTrial, parseVersionDetail, parseVersions, parseWorkspaceAlerts } from '../parse'
import { CATALOG_ID, WORKED_DOCUMENT } from './fixtures'

const ROW = {
  version: 'v1', status: 'replaced', note: null, created_at: '2026-12-10T09:00:00Z', by_you: false,
  saved_by_name: 'Ana', can_restore: true,
}

describe('the history', () => {
  it('reads the versions and one version with its document', () => {
    expect(parseVersions({ versions: [ROW] })).toEqual([ROW])
    expect(parseVersionDetail({ ...ROW, document: WORKED_DOCUMENT })?.document).toEqual(WORKED_DOCUMENT)
  })

  it('refuses an unknown status and a version without its document', () => {
    expect(parseVersions({ versions: [{ ...ROW, status: 'archived' }] })).toBeNull()
    expect(parseVersionDetail(ROW)).toBeNull()
  })

  it('reads a comparison with nothing on the left', () => {
    const left = { version: null, status: null, created_at: null, document: null }
    const right = { version: 'v2', status: 'waiting', created_at: '2026-12-10T10:00:00Z', document: WORKED_DOCUMENT }
    const changes = [{ component: '(page)', change: 'changed', props: ['feeds'] }]
    expect(parseComparison({ left, right, changes })).toEqual({ left, right, changes })
    expect(parseComparison({ left, right, changes: [{ ...changes[0], change: 'moved' }] })).toBeNull()
  })
})

describe('the catalogue', () => {
  const words = {
    id: CATALOG_ID, version: '1.0', rules: ['One message.'],
    components: [{
      name: 'Stat', on: 'any', draws: 'One figure.',
      properties: [{ name: 'label', required: true, binds: false, what: 'Its name.' }],
    }],
  }

  it('reads the catalogue in words and keeps the catalog document as served', () => {
    const answer = parseCatalogue({ catalogue: { catalogId: CATALOG_ID }, words })
    expect(answer?.words.components[0].name).toBe('Stat')
    expect(answer?.catalogue).toEqual({ catalogId: CATALOG_ID })
  })

  it('refuses another catalogue and an unknown placement', () => {
    expect(parseCatalogue({ catalogue: {}, words: { ...words, id: 'other' } })).toBeNull()
    const placed = { ...words, components: [{ ...words.components[0], on: 'everywhere' }] }
    expect(parseCatalogue({ catalogue: {}, words: placed })).toBeNull()
  })
})

describe('the sources and a trial', () => {
  const sources = {
    automatos: [{ read: 'board.stats', label: 'Board', params: { period: ['7d', '30d'] }, outline: { columns: [] } }],
    modules: [{ module: 'acme.ops', label: 'Ops', types: [{ type: 'case', label: 'Cases', fields: [{ name: 'title', label: 'Title', type: 'text' }] }] }],
    apps: [{ app: 'SHOP', label: 'Shop', read_actions: 4 }],
    tools: { available: true, reason: null },
    app: null,
  }

  it('reads the sources, with and without one app, defaulting absent datasources to []', () => {
    expect(parseSources(sources)).toEqual({ ...sources, datasources: [], telemetry_enabled: false })
    const app = { app: 'SHOP', label: 'Shop', actions: [{ action: 'SHOP_LIST_ORDERS', label: 'List orders', what: '', input: {}, output: {} }] }
    expect(parseSources({ ...sources, app })?.app).toEqual(app)
    const ds = [{ connection_id: 'ds-1', name: 'Cluster Prometheus', engine: 'prometheus', name_label: 'Cluster Prometheus (prometheus)' }]
    const parsedWithDs = parseSources({ ...sources, datasources: ds, datasource: { metric_names: ['up'] } })
    expect(parsedWithDs?.datasources).toEqual(ds)
    expect(parsedWithDs?.telemetry_enabled).toBe(true)
    expect(parsedWithDs?.datasource).toEqual({ metric_names: ['up'] })
    expect(parseSources({ ...sources, datasources: null })).toBeNull()
    expect(parseSources({ ...sources, datasources: [{ connection_id: '', name: 'Bad' }] })).toBeNull()
    expect(parseSources({ ...sources, tools: { available: 'yes', reason: null } })).toBeNull()
  })

  it('reads workspace alerts and refuses malformed entries', () => {
    const alert = {
      id: 42, fingerprint: 'fp-1', alertname: 'HighErrorRate', severity: 'critical', status: 'firing',
      service: 'checkout', instance: 'pod-1', labels: { dashboard_id: 'd-1' }, annotations: { summary: '5xx > 5%' },
      starts_at: '2026-12-15T10:00:00Z', ends_at: null, generator_url: null,
      created_at: '2026-12-15T10:00:00Z', updated_at: null, resolved_at: null,
    }
    const answer = { alerts: [alert], count: 1, total: 1, firing: 1 }
    expect(parseWorkspaceAlerts(answer)).toEqual(answer)
    expect(parseWorkspaceAlerts({ ...answer, alerts: [{ ...alert, status: '' }] })).toBeNull()
    expect(parseWorkspaceAlerts({ alerts: [alert], count: 1 })).toBeNull()
  })

  it('reads a trial and refuses an unknown status', () => {
    const trial = { status: 'ok', data: { value: 3 }, outline: null, error: null, took_ms: 120, keys_hidden: false }
    expect(parseTrial(trial)).toEqual(trial)
    expect(parseTrial({ ...trial, status: 'fine' })).toBeNull()
  })
})
