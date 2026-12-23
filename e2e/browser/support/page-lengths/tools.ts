import type { Page } from '@playwright/test'
import { answerRead, type JsonObject } from './answers'
import { cycle, many, SAMPLE_AGENTS } from './sample'

// PRD-315 fixes 4.3 to 4.5: a workspace with 30 connected apps, two whose sign-in ran out, a catalogue of 900,
// and something in every developer block, for Tools & Integrations. Nothing in a block is wrong, so each one
// stays folded: a block with a fault opens itself (components/tools/developer-faults.ts).

export const CONNECTED_APPS = 30
/** `Your apps` shows this many before Show more (components/tools/your-apps-section.tsx). */
export const YOUR_APPS_SHOWN = 12
const EXPIRED_APPS = 2
const CATALOGUE_APPS = 900
const EVERY_AGENT_ID = SAMPLE_AGENTS.map((agent) => agent.id)

const APP_KINDS = ['Calendar', 'Mail', 'Files', 'Notes', 'Forms', 'Invoices', 'Chat', 'Tickets', 'Maps', 'Surveys'] as const
const APP_MAKERS = ['Harbour', 'Meadow', 'Slate', 'Copper', 'Willow'] as const

function appName(index: number): string {
  const maker = cycle(APP_MAKERS, Math.floor(index / APP_KINDS.length))
  const series = Math.floor(index / (APP_KINDS.length * APP_MAKERS.length))
  return `${maker} ${cycle(APP_KINDS, index)}${series === 0 ? '' : ` ${series + 1}`}`
}

function slug(name: string): string {
  return name.toUpperCase().replace(/[^A-Z0-9]+/g, '_')
}

/** The agents an app is given to: none, one, two or three of them. */
function agentsOf(index: number): readonly JsonObject[] {
  return many(index % 4, (offset) => {
    const agent = cycle(SAMPLE_AGENTS, index * 3 + offset)
    return { id: agent.id, name: agent.name }
  })
}

/** One of `apps` in `GET /api/tools/connected` (`ConnectedApp`, frontend/lib/tools/app-types.ts). */
function connectedApp(index: number): JsonObject {
  const name = appName(index)
  return {
    id: index + 1, app_name: slug(name), status: 'active', display_name: name, categories: ['productivity'],
    description: 'Reads and writes in this app for your agents.', action_count: 12 + index, trigger_count: 2,
    triggers: [], agents: agentsOf(index),
  }
}

/** One of `needs_connecting` in the same answer: an app whose sign-in ran out. */
function expiredApp(index: number): JsonObject {
  const name = appName(CONNECTED_APPS + index)
  return {
    app_name: slug(name), display_name: name, reason: 'expired', categories: [], auth_schemes: ['OAUTH2'],
    agents: agentsOf(index + 1),
  }
}

function catalogueApp(index: number): JsonObject {
  const name = appName(CONNECTED_APPS + EXPIRED_APPS + index)
  return {
    app_name: slug(name), display_name: name, description: 'What agents can read and do in this app.',
    categories: ['productivity'], auth_schemes: ['OAUTH2'], action_count: 20, trigger_count: 1, triggers: [],
  }
}

/** The page of the catalogue the address asks for. */
function cataloguePage(url: URL): JsonObject {
  const offset = Number(url.searchParams.get('offset') ?? 0)
  const limit = Number(url.searchParams.get('limit') ?? CATALOGUE_APPS)
  const left = Math.max(0, Math.min(limit, CATALOGUE_APPS - offset))
  return { apps: many(left, (index) => catalogueApp(offset + index)), total_apps: CATALOGUE_APPS, last_synced: null }
}

const PACK = {
  name: 'orders', title: 'Orders', version: '1.0.0', description: 'Reads orders and stock.', credential_id: 1,
  agents: EVERY_AGENT_ID, tools: [],
} as const

const CONNECTION = {
  id: 1, name: 'Orders key', driver: 'generic_api', driver_label: 'API key', health: 'connected', test_status: 'passed',
} as const

function server(index: number): JsonObject {
  const name = cycle(['library', 'timetable', 'glossary'], index)
  return {
    name, display_name: `${name.charAt(0).toUpperCase()}${name.slice(1)}`, endpoint_url: `https://${name}.example.test/mcp`,
    credential_id: null, allow_tools: [], max_tools: 30, trust_read_only_hints: false, read_only_tools: [],
    agents: EVERY_AGENT_ID, discovered_tool_count: 7, effective_tool_count: 7, tools: [],
  }
}

const DATASOURCE = {
  id: 'metrics', workspace_id: 'sample', name: 'Metrics', engine: 'prometheus', base_url: 'https://metrics.example.test',
  auth_mode: 'bearer', credential_id: 3, credential_name: 'Metrics key', credential_source_kind: 'internal_encrypted',
  has_credential: true, tenant_label: 'namespace', tenant_values: ['shop'], min_interval_seconds: null, is_enabled: true,
  allow_agent_read: false, created_at: null, updated_at: null,
} as const

const NO_CLUSTER = {
  available: false, engine: 'prometheus', base_url: null, tenant_label: null, allowed_tenant_values: [],
} as const

const SANDBOXES = {
  allows_coding_sandboxes: true, edition: 'local', allowed_drivers: ['docker_local'], registered_drivers: ['docker_local'],
  default_driver: 'docker_local', allowed_images: [], max_ttl_seconds: 3600, max_concurrent_per_workspace: 3,
  policy_plane_mode: 'on', git_proxy_configured: true, runner_configured: true, sessions: [], recent_audits: [],
} as const

const INTEGRATIONS_ON = {
  available: true, reason: null, key_configured: true, apps_cached: CATALOGUE_APPS, last_sync: null, sync_status: null,
  sync_error: null,
} as const

export async function answerTools(page: Page): Promise<void> {
  await answerRead(page, '/api/tools/integrations/status', INTEGRATIONS_ON)
  await answerRead(page, '/api/tools/connected', {
    apps: many(CONNECTED_APPS, connectedApp), total: CONNECTED_APPS, needs_connecting: many(EXPIRED_APPS, expiredApp),
  })
  await answerRead(page, '/api/tools/marketplace', cataloguePage)
  await answerRead(page, '/api/partner-packs', { packs: [PACK] })
  await answerRead(page, '/api/partner-packs/connections', { connections: [CONNECTION] })
  await answerRead(page, '/api/mcp-connectors', { servers: many(3, server) })
  await answerRead(page, '/api/dashboards/datasources', { datasources: [DATASOURCE] })
  await answerRead(page, '/api/dashboards/datasources/cluster-defaults', NO_CLUSTER)
  await answerRead(page, '/api/sandboxes/status', SANDBOXES)
}
