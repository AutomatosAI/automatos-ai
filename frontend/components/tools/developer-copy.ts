/**
 * PRD-315 4.3 to 4.5 — the words of the developer blocks at the foot of Tools & Integrations (custom connectors, MCP
 * servers, telemetry datasources, coding sandboxes) and of the page's Add menu. A block's own Add button, shown
 * while the block is empty, reads the same words as the menu's item.
 */
import type { TelemetryDatasource } from '@/lib/api/datasources'
import type { ConnectorConnectionView, InstalledPackView } from './connector-types'
import type { McpServerView } from './mcp-connector-types'
import type { SandboxStatusView } from './sandbox-types'
import { faultyConnections, faultyDatasources, failedSandboxes, serversWithoutAgents } from './developer-faults'

export const DEVELOPER_TITLE = 'For developers'

/** The Add menu, and each block's own Add button. */
export const ADD = 'Add'
export const CONNECT_AN_APP = 'Connect an app'
export const ADD_CONNECTOR = 'Add a connector'
export const ADD_CONNECTION = 'Add a connection'
export const ADD_SERVER = 'Add an MCP server'
export const ADD_DATASOURCE = 'Add a telemetry datasource'

export const CONNECT_AN_APP_LINE = 'Gmail, Slack, Notion and the rest of All apps'
export const ADD_CONNECTOR_LINE = 'An API that is not under All apps'
export const ADD_CONNECTION_LINE = 'A sign-in that a connector uses'
export const ADD_SERVER_LINE = 'The tools of a server you choose'
export const ADD_DATASOURCE_LINE = 'Prometheus or Loki, for dashboards and alerts'

export const CONNECTORS_TITLE = 'Custom connectors'
export const CONNECTORS_LINE =
  'For an API that is not under All apps, such as one of your own. A connector lists what agents may do there, and a connection is the sign-in it uses.'
export const NO_CONNECTORS = 'No connectors yet.'
export const NO_CONNECTIONS = 'No connections yet.'
export const CREATE_GITHUB_APP = 'Create a GitHub App'
export const CREATE_GITHUB_APP_LINE =
  'Opens GitHub with the permissions filled in. Save the App ID, Installation ID and private key it gives you as a connection.'

export const SERVERS_TITLE = 'MCP servers'
export const SERVERS_LINE =
  'Give agents the tools of an MCP server, yours or one you trust. You choose which tools, and which agents may use them.'
export const NO_SERVERS = 'No MCP servers yet.'

export const DATASOURCES_TITLE = 'Telemetry datasources'
export const DATASOURCES_LINE = 'Read-only connections to Prometheus and Loki, for live dashboards and alerts.'
export const NO_DATASOURCES = 'No telemetry datasources yet.'

export const SANDBOXES_TITLE = 'Coding sandboxes'
export const SANDBOXES_LINE =
  'Temporary, closed-off places where agents work on code. Each one can push only to its own Git branches.'

/** What each Remove, Delete and Destroy asks first (PRD-315 8.5), in the words of what the server does. */
export const removeConnectorTitle = (title: string) => `Remove the connector ${title}?`
export const REMOVE_CONNECTOR_LINE =
  'Agents lose its tools at once. The connection it signs in with is kept. To have the connector back, you have to add it again.'
export const removeServerTitle = (name: string) => `Remove the MCP server ${name}?`
export const REMOVE_SERVER_LINE =
  'Every agent that uses it loses its tools. The server itself is not touched. To have it back, you have to add it again and choose its tools and agents.'
export const deleteDatasourceTitle = (name: string) => `Delete the datasource ${name}?`
export const DELETE_DATASOURCE_LINE =
  'Its connection settings are deleted, and this cannot be undone. If a dashboard reads it, you are asked again first.'
/** The second question, when dashboards read it: "Delete the datasource Cluster Prom? 2 dashboards use it". */
export const deleteUsedDatasourceTitle = (name: string, dashboards: number) =>
  `Delete the datasource ${name}? ${dashboards === 1 ? '1 dashboard uses it' : `${dashboards} dashboards use it`}`
export const DATASOURCE_USED_LINE =
  'The figures these dashboards read from it stop, and say that it was removed. This cannot be undone.'
export const destroySandboxTitle = (name: string) => `Destroy the sandbox ${name}?`
export const DESTROY_SANDBOX_LINE =
  'It is stopped, and its access to Git is taken back. Work in it that was not pushed is lost. This cannot be undone.'

export const NONE_YET = 'None yet'
export const CLUSTER_READY = 'Cluster Prometheus is ready to connect'
export const SANDBOXES_NOT_READY = 'Not ready on this install'

/** "1 server", "2 servers". */
function counted(count: number, one: string, many = `${one}s`): string {
  return `${count} ${count === 1 ? one : many}`
}

/** What a closed block holds, and what is wrong in it after a full stop. */
function withFault(held: string, fault: string | null): string {
  return fault ? `${held}. ${fault}` : held
}

/** "1 connector, 2 connections. 1 connection is not working". */
export function connectorsSummary(packs: readonly InstalledPackView[], connections: readonly ConnectorConnectionView[]): string {
  if (packs.length === 0 && connections.length === 0) return NONE_YET
  const broken = faultyConnections(connections).length
  const fault = broken > 0 ? `${counted(broken, 'connection is', 'connections are')} not working` : null
  return withFault(`${counted(packs.length, 'connector')}, ${counted(connections.length, 'connection')}`, fault)
}

/** "No agent can use it", or how many of the servers no agent can use. */
function unusedLine(unused: number, servers: number): string | null {
  if (unused === 0) return null
  if (unused < servers) return `No agent can use ${unused} of them`
  return servers === 1 ? 'No agent can use it' : 'No agent can use them'
}

/** "2 servers, 14 tools": the tools the workspace switched on. */
export function serversSummary(servers: readonly McpServerView[]): string {
  if (servers.length === 0) return NONE_YET
  const tools = servers.reduce((sum, server) => sum + server.effective_tool_count, 0)
  const held = `${counted(servers.length, 'server')}, ${counted(tools, 'tool')}`
  return withFault(held, unusedLine(serversWithoutAgents(servers).length, servers.length))
}

/** "2 datasources". With none, whether one is ready to connect with one press. */
export function datasourcesSummary(datasources: readonly TelemetryDatasource[], clusterReady: boolean): string {
  if (datasources.length === 0) return clusterReady ? `${NONE_YET}. ${CLUSTER_READY}` : NONE_YET
  const broken = faultyDatasources(datasources).length
  return withFault(counted(datasources.length, 'datasource'), broken > 0 ? `${broken} without a credential` : null)
}

/** "1 running, 1 failed". */
export function sandboxesSummary(status: SandboxStatusView, ready: boolean): string {
  const running = status.sessions.filter((session) => session.status === 'active').length
  const failed = failedSandboxes(status.sessions).length
  const runningLine = running > 0 ? `${running} running` : 'None running'
  if (failed > 0) return `${runningLine}, ${failed} failed`
  return running === 0 && !ready ? SANDBOXES_NOT_READY : runningLine
}
