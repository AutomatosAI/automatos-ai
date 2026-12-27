/**
 * PRD-315 4.3, 4.4 — what core answers for the whole Tools & Integrations page, in the routes' wire shapes, for the
 * tests that draw the page: a workspace with every developer block filled and nothing wrong in it, and builders for
 * the apps and rows a test puts in its place.
 */
import type { ClusterProxyDefaults, TelemetryDatasource } from '@/lib/api/datasources'
import type { ConnectorConnectionView, InstalledPackView } from '../connector-types'
import { DEVELOPER_BLOCKS } from '../developer-block-ids'
import type { McpServerView } from '../mcp-connector-types'
import type { SandboxSessionView, SandboxStatusView } from '../sandbox-types'

export const PACKS_PATH = '/api/partner-packs'
export const CONNECTIONS_PATH = '/api/partner-packs/connections'
export const SERVERS_PATH = '/api/mcp-connectors'
export const DATASOURCES_PATH = '/api/dashboards/datasources'
export const CLUSTER_PATH = '/api/dashboards/datasources/cluster-defaults'
export const SANDBOXES_PATH = '/api/sandboxes/status'
export const UNIFIED_CONNECTIONS_PATH = '/api/v1/connections'
/** What core refuses someone who may not manage the workspace. */
export const MANAGERS_ONLY = [PACKS_PATH, SERVERS_PATH, SANDBOXES_PATH] as const

/** The test id of a developer block's card. */
export const blockTestId = (block: keyof typeof DEVELOPER_BLOCKS) => `${DEVELOPER_BLOCKS[block]}-section`

const pad = (index: number) => String(index).padStart(2, '0')

/** "Connected 01": a connected app, as `GET /api/tools/connected` sends it. */
export function connectedApp(index: number) {
  return {
    id: index, app_name: `CONNECTED_${pad(index)}`, status: 'active', display_name: `Connected ${pad(index)}`, categories: [],
    action_count: 3, trigger_count: 0, triggers: [], agents: [],
  }
}

/** "Expired 01": an app whose sign-in expired. */
export function expiredApp(index: number) {
  return { app_name: `EXPIRED_${pad(index)}`, display_name: `Expired ${pad(index)}`, reason: 'expired', categories: [], auth_schemes: ['OAUTH2'], agents: [] }
}

/** "Catalogue 01": an app nobody connected. */
export function catalogueApp(index: number) {
  return { app_name: `CATALOGUE_${pad(index)}`, display_name: `Catalogue ${pad(index)}`, categories: [], auth_schemes: [], action_count: 2, trigger_count: 0, triggers: [] }
}

export function many<Row>(count: number, build: (index: number) => Row): Row[] {
  return Array.from({ length: count }, (_, i) => build(i + 1))
}

export function pack(changes: Partial<InstalledPackView> = {}): InstalledPackView {
  return { name: 'orders', title: 'Orders', version: '1.0.0', description: 'Reads orders.', credential_id: 1, agents: [1], tools: [], ...changes }
}

export function connection(changes: Partial<ConnectorConnectionView> = {}): ConnectorConnectionView {
  return { id: 1, name: 'Orders key', driver: 'generic_api', driver_label: 'API key', health: 'connected', test_status: 'passed', ...changes }
}

export function server(changes: Partial<McpServerView> = {}): McpServerView {
  return {
    name: 'alpha', display_name: 'Alpha', endpoint_url: 'https://alpha.example.test/mcp', credential_id: null, allow_tools: [],
    max_tools: 30, trust_read_only_hints: false, read_only_tools: [], agents: [1], discovered_tool_count: 7,
    effective_tool_count: 7, tools: [], ...changes,
  }
}

export function datasource(changes: Partial<TelemetryDatasource> = {}): TelemetryDatasource {
  return {
    id: 'metrics', workspace_id: 'ws', name: 'Metrics', engine: 'prometheus', base_url: 'https://metrics.example.test', auth_mode: 'bearer',
    credential_id: 3, credential_name: 'Metrics key', credential_source_kind: 'internal_encrypted', has_credential: true, tenant_label: 'namespace',
    tenant_values: ['shop'], min_interval_seconds: null, is_enabled: true, allow_agent_read: false, created_at: null, updated_at: null, ...changes,
  }
}

export function session(changes: Partial<SandboxSessionView> = {}): SandboxSessionView {
  return {
    session_id: 'session-1', task_id: 'TASK-1', agent_id: 1, driver: 'docker_local', status: 'active', repo: 'acme/shop',
    branch_prefix: 'automatos/task-1', image_ref: 'sandbox:local', egress_mode: 'git_proxy_only', allow_write: true,
    created_at: null, expires_at: null, destroyed_at: null, ...changes,
  }
}

export function sandboxes(changes: Partial<SandboxStatusView> = {}): SandboxStatusView {
  return {
    allows_coding_sandboxes: true, edition: 'local', allowed_drivers: ['docker_local'], registered_drivers: ['docker_local'],
    default_driver: 'docker_local', allowed_images: [], max_ttl_seconds: 3600, max_concurrent_per_workspace: 3, policy_plane_mode: 'on',
    git_proxy_configured: true, runner_configured: true, sessions: [session()], recent_audits: [], ...changes,
  }
}

export interface ToolsWorld {
  readonly connected: readonly unknown[]
  readonly waiting: readonly unknown[]
  readonly catalogue: readonly unknown[]
  readonly packs: readonly InstalledPackView[]
  readonly connections: readonly ConnectorConnectionView[]
  readonly servers: readonly McpServerView[]
  readonly datasources: readonly TelemetryDatasource[]
  readonly cluster: ClusterProxyDefaults
  readonly sandboxes: SandboxStatusView
  /** The routes that refuse this person, or that this install does not have. */
  readonly refused: readonly string[]
}

const NO_CLUSTER: ClusterProxyDefaults = { available: false, engine: 'prometheus', base_url: null, tenant_label: null, allowed_tenant_values: [] }
export const CLUSTER: ClusterProxyDefaults = {
  available: true, engine: 'prometheus', base_url: 'http://metrics.example.test', tenant_label: 'namespace', allowed_tenant_values: ['shop'],
}

/** Every block filled, and nothing wrong in any. */
export function filledWorld(changes: Partial<ToolsWorld> = {}): ToolsWorld {
  return {
    connected: many(3, connectedApp), waiting: [], catalogue: many(20, catalogueApp), packs: [pack()],
    connections: [connection(), connection({ id: 2, name: 'Stock key' })], servers: [server(), server({ name: 'beta', display_name: 'Beta' })],
    datasources: [datasource()], cluster: NO_CLUSTER, sandboxes: sandboxes(), refused: [], ...changes,
  }
}

/** Every block on the page, and nothing in any. */
export function emptyWorld(changes: Partial<ToolsWorld> = {}): ToolsWorld {
  return filledWorld({ packs: [], connections: [], servers: [], datasources: [], sandboxes: sandboxes({ sessions: [] }), ...changes })
}

/** The page of the catalogue the address asks for; a search matches the name. */
function cataloguePage(world: ToolsWorld, url: URL) {
  const search = (url.searchParams.get('search') ?? '').toLowerCase()
  const offset = Number(url.searchParams.get('offset'))
  const found = world.catalogue.filter((app) => JSON.stringify(app).toLowerCase().includes(search))
  return { apps: found.slice(offset, offset + Number(url.searchParams.get('limit'))), total_apps: found.length, last_synced: null }
}

/** What a GET of `path` answers in `world`; a refused route throws, as the api client does. */
export function answerOf(world: ToolsWorld, path: string): unknown {
  const url = new URL(path, 'http://core.test')
  if (world.refused.includes(url.pathname)) throw Object.assign(new Error('HTTP 403'), { status: 403 })
  switch (url.pathname) {
    case '/api/tools/connected':
      return { apps: world.connected, total: world.connected.length, needs_connecting: world.waiting }
    case '/api/tools/stats': return { total_apps: 900, last_synced: null, categories: {} }
    case '/api/tools/marketplace': return cataloguePage(world, url)
    case PACKS_PATH: return { packs: world.packs }
    case CONNECTIONS_PATH: return { connections: world.connections }
    case SERVERS_PATH: return { servers: world.servers }
    case DATASOURCES_PATH: return { datasources: world.datasources }
    case CLUSTER_PATH: return world.cluster
    case SANDBOXES_PATH: return world.sandboxes
    case UNIFIED_CONNECTIONS_PATH:
      return {
        workspace_id: 'ws-1',
        edition: 'local',
        composio_enabled: true,
        total: 0,
        silo_counts: {},
        connections: [],
        suggestions: [],
      }
    default: return []
  }
}

/** jsdom has no layout: the app's menus and lists look for these. */
export class NoObserver {
  observe() {}
  unobserve() {}
  disconnect() {}
  takeRecords() { return [] }
}

/** `GET /api/tools/integrations/status` of an install that connects apps. */
export const INTEGRATIONS_ON = {
  available: true, reason: null, key_configured: true, apps_cached: 900, last_sync: null, sync_status: null, sync_error: null,
}
