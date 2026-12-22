/**
 * PRD-315 4.3 — what is wrong in a developer block, read from what its route answers. A block with a fault starts
 * open (use-developer-blocks.ts), and its closed card says so (developer-copy.ts). Each answer is the ids of what is
 * wrong, so closing the card is remembered for these faults and a new one opens it again.
 */
import type { TelemetryDatasource } from '@/lib/api/datasources'
import type { ConnectorConnectionView } from './connector-types'
import type { McpServerView } from './mcp-connector-types'
import type { SandboxSessionView } from './sandbox-types'

const FAILED = 'failed'
/** Sign-in modes that need no credential of their own. */
const NEEDS_NO_CREDENTIAL: ReadonlySet<TelemetryDatasource['auth_mode']> = new Set(['none', 'cluster_proxy'])

/** Connections that expired or failed their last test. One switched off on purpose is not a fault. */
export function faultyConnections(connections: readonly ConnectorConnectionView[]): readonly string[] {
  return connections
    .filter((one) => one.health === 'expired' || (one.health !== 'disabled' && one.test_status === FAILED))
    .map((one) => String(one.id))
}

/** Servers no agent may use: their tools reach nobody. The route tells no other failure of a server. */
export function serversWithoutAgents(servers: readonly McpServerView[]): readonly string[] {
  return servers.filter((server) => server.agents.length === 0).map((server) => server.name)
}

/** Datasources switched on whose credential is gone, so nothing can be read through them. */
export function faultyDatasources(datasources: readonly TelemetryDatasource[]): readonly string[] {
  return datasources
    .filter((one) => one.is_enabled && !NEEDS_NO_CREDENTIAL.has(one.auth_mode) && !one.has_credential)
    .map((one) => one.id)
}

export function failedSandboxes(sessions: readonly SandboxSessionView[]): readonly string[] {
  return sessions.filter((session) => session.status === FAILED).map((session) => session.session_id)
}
