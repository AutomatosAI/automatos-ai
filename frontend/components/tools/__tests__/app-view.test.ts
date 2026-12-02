/**
 * PRD-286 Wave 2 — the one app shape Tools & Integrations draws (app-view.ts): the three API shapes
 * mapped once, the browser search of Your apps, the sort, and the stats row.
 */
import { describe, expect, it } from 'vitest'

import {
  NO_DESCRIPTION,
  catalogueAppView,
  connectedAppView,
  firstCategory,
  formatAuthScheme,
  matchesSearch,
  needsConnectingView,
  sortApps,
  toolsStats,
} from '../app-view'

const gmail = connectedAppView({
  app_name: 'GMAIL', display_name: 'Gmail', description: 'Email by Google.', connected_at: '2026-11-01T10:00:00+00:00',
  action_count: 12, trigger_count: 2, agents: [{ id: 1, name: 'Writer' }],
})
const asana = connectedAppView({ app_name: 'ASANA', display_name: 'Asana', connected_at: '2026-11-20T10:00:00+00:00', action_count: 5, trigger_count: -1 })

describe('mapping', () => {
  it('a connected app: its names, counts and agents; a missing description reads as none', () => {
    expect(gmail).toMatchObject({ name: 'GMAIL', displayName: 'Gmail', connected: true, actionCount: 12, triggerCount: 2 })
    expect(gmail.agents).toEqual([{ id: 1, name: 'Writer' }])
    expect(asana.description).toBe(NO_DESCRIPTION)
    expect(asana.triggerCount).toBe(0)
  })

  it('an app agents need, and a catalogue app: not connected, with their sign-in methods', () => {
    const slack = needsConnectingView({ app_name: 'SLACK', auth_schemes: ['OAUTH2'], agents: [{ id: 2, name: 'Ops' }] })
    expect(slack).toMatchObject({ name: 'SLACK', displayName: 'SLACK', connected: false, authSchemes: ['OAUTH2'] })
    const notion = catalogueAppView({ app_name: 'NOTION', display_name: 'Notion', categories: ['Productivity', 'Docs'] })
    expect(notion).toMatchObject({ connected: false, agents: [], triggers: [] })
    expect(firstCategory(notion)).toBe('Productivity')
    expect(firstCategory(slack)).toBe('Integration')
  })

  it('an app agents need keeps the description and triggers the server sends, as a connected app does', () => {
    const trigger = { name: 'SLACK_NEW_MESSAGE', display_name: 'New message' }
    const slack = needsConnectingView({ app_name: 'SLACK', description: 'Team chat.', triggers: [trigger] })
    expect(slack).toMatchObject({ description: 'Team chat.', triggers: [trigger], connected: false })
    expect(needsConnectingView({ app_name: 'SLACK' })).toMatchObject({ description: NO_DESCRIPTION, triggers: [] })
  })

  it('PRD-286 W5: an app whose sign-in expired is marked so; any other reason, or none, is an app agents need', () => {
    expect(needsConnectingView({ app_name: 'GMAIL', reason: 'expired', agents: [] })).toMatchObject({ expired: true, connected: false })
    expect(needsConnectingView({ app_name: 'SLACK', reason: 'agents' }).expired).toBe(false)
    expect(needsConnectingView({ app_name: 'SLACK' }).expired).toBe(false)
    expect(needsConnectingView({ app_name: 'SLACK', reason: 'something-new' }).expired).toBe(false)
    expect(needsConnectingView({ app_name: 'SLACK', reason: null }).expired).toBe(false)
    expect(connectedAppView({ app_name: 'GMAIL' }).expired).toBeFalsy()
    expect(catalogueAppView({ app_name: 'GMAIL' }).expired).toBeFalsy()
  })
})

describe('the browser search and the sort of Your apps', () => {
  it('matches the display name, the app name or the description, ignoring case', () => {
    expect(matchesSearch(gmail, 'gma')).toBe(true)
    expect(matchesSearch(gmail, 'GOOGLE')).toBe(true)
    expect(matchesSearch(gmail, '')).toBe(true)
    expect(matchesSearch(gmail, 'slack')).toBe(false)
  })

  it('sorts by name, or by the most recently connected, without changing the list it was given', () => {
    const apps = [gmail, asana]
    expect(sortApps(apps, 'name').map((app) => app.name)).toEqual(['ASANA', 'GMAIL'])
    expect(sortApps(apps, 'updated').map((app) => app.name)).toEqual(['ASANA', 'GMAIL'])
    expect(sortApps([asana, gmail], 'updated').map((app) => app.name)).toEqual(['ASANA', 'GMAIL'])
    expect(apps.map((app) => app.name)).toEqual(['GMAIL', 'ASANA'])
  })
})

describe('the stats row', () => {
  it('counts the connected apps, the apps agents need, and the connected apps’ tools and triggers', () => {
    const needed = [needsConnectingView({ app_name: 'SLACK', action_count: 30 })]
    expect(toolsStats([gmail, asana], needed)).toEqual({ connectedApps: 2, needsConnecting: 1, toolsAvailable: 17, triggers: 2 })
  })
})

describe('sign-in methods', () => {
  it.each([
    ['OAUTH2', 'OAuth2'],
    ['BEARER_TOKEN', 'Bearer Token'],
    ['API_KEY', 'API Key'],
    ['BASIC', 'Basic Auth'],
    ['no_auth', 'NO AUTH'],
  ])('%s reads as %s', (scheme, words) => {
    expect(formatAuthScheme(scheme)).toBe(words)
  })
})
