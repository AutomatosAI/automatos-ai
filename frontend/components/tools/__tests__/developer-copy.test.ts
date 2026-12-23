/**
 * PRD-315 4.3 — what counts as a fault in each developer block, the one line its closed card says, and the titles of
 * the rows of apps that wait for a sign-in.
 */
import { describe, expect, it } from 'vitest'

import { neededTitle, signInAgainTitle } from '../copy'
import { connectorsSummary, datasourcesSummary, sandboxesSummary, serversSummary } from '../developer-copy'
import { failedSandboxes, faultyConnections, faultyDatasources, serversWithoutAgents } from '../developer-faults'
import { connection, datasource, pack, sandboxes, server, session } from './tools-world'

describe('custom connectors', () => {
  it('count the connectors and the connections, and say how many connections do not work', () => {
    expect(connectorsSummary([], [])).toBe('None yet')
    expect(connectorsSummary([pack()], [connection()])).toBe('1 connector, 1 connection')
    expect(connectorsSummary([], [connection(), connection({ id: 2 })])).toBe('0 connectors, 2 connections')
    expect(connectorsSummary([pack()], [connection(), connection({ id: 2, health: 'expired' })]))
      .toBe('1 connector, 2 connections. 1 connection is not working')
  })

  it('a connection is at fault when it expired or failed its test; not tested, or switched off, is not a fault', () => {
    const rows = [
      connection({ id: 1, health: 'expired', test_status: 'expired' }),
      connection({ id: 2, health: 'needs_test', test_status: 'failed' }),
      connection({ id: 3, health: 'needs_test', test_status: 'not_tested' }),
      connection({ id: 4, health: 'disabled', test_status: 'failed' }),
      connection({ id: 5 }),
    ]
    expect(faultyConnections(rows)).toEqual(['1', '2'])
  })
})

describe('MCP servers', () => {
  it('count the servers and the tools switched on, and say how many servers no agent can use', () => {
    expect(serversSummary([])).toBe('None yet')
    expect(serversSummary([server({ effective_tool_count: 1 })])).toBe('1 server, 1 tool')
    expect(serversSummary([server(), server({ name: 'beta' })])).toBe('2 servers, 14 tools')
    expect(serversSummary([server(), server({ name: 'beta', agents: [] })])).toBe('2 servers, 14 tools. No agent can use 1 of them')
    expect(serversSummary([server({ agents: [] })])).toBe('1 server, 7 tools. No agent can use it')
    expect(serversSummary([server({ agents: [] }), server({ name: 'beta', agents: [] })])).toBe('2 servers, 14 tools. No agent can use them')
    expect(serversWithoutAgents([server(), server({ name: 'beta', agents: [] })])).toEqual(['beta'])
  })
})

describe('telemetry datasources', () => {
  it('count them, and with none say whether one is ready to connect', () => {
    expect(datasourcesSummary([], false)).toBe('None yet')
    expect(datasourcesSummary([], true)).toBe('None yet. Cluster Prometheus is ready to connect')
    expect(datasourcesSummary([datasource(), datasource({ id: 'logs', has_credential: false })], false)).toBe('2 datasources. 1 without a credential')
  })

  it('one is at fault when it is on and its credential is gone', () => {
    const rows = [
      datasource({ id: 'gone', has_credential: false }),
      datasource({ id: 'off', has_credential: false, is_enabled: false }),
      datasource({ id: 'open', auth_mode: 'none', has_credential: false }),
      datasource({ id: 'cluster', auth_mode: 'cluster_proxy', has_credential: false }),
      datasource(),
    ]
    expect(faultyDatasources(rows)).toEqual(['gone'])
  })
})

describe('coding sandboxes', () => {
  it('say how many run and how many failed, or that this install is not ready for them', () => {
    const failed = session({ session_id: 'session-2', status: 'failed' })
    expect(sandboxesSummary(sandboxes(), true)).toBe('1 running')
    expect(sandboxesSummary(sandboxes({ sessions: [session(), failed] }), true)).toBe('1 running, 1 failed')
    expect(sandboxesSummary(sandboxes({ sessions: [] }), true)).toBe('None running')
    expect(sandboxesSummary(sandboxes({ sessions: [] }), false)).toBe('Not ready on this install')
    expect(failedSandboxes([session(), failed])).toEqual(['session-2'])
  })
})

describe('the rows of apps that wait for a sign-in', () => {
  it('say how many, and leave out "you" for someone who may not sign in to them', () => {
    expect(signInAgainTitle(1, true)).toBe('1 app needs you to sign in again')
    expect(signInAgainTitle(2, true)).toBe('2 apps need you to sign in again')
    expect(signInAgainTitle(2, false)).toBe('2 apps need signing in again')
    expect(neededTitle(1)).toBe('1 app your agents need is not connected')
    expect(neededTitle(2)).toBe('2 apps your agents need are not connected')
  })
})
