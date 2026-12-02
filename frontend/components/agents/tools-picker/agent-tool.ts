/**
 * PRD-286 Wave 3 — the agent Tools tab's shapes, typed once for the three forms that draw it
 * (create-agent-modal, agent-configuration-modal, agent-configuration).
 *
 * An app is a service a workspace connects (Gmail); a tool is one action an app gives an agent.
 * The tab ticks apps; the form saves their ids as `tool_ids`.
 */
import type { CatalogueApp, ConnectedApp } from '@/lib/tools/app-types'
import { toolIdOf } from '@/lib/tools/stable-tool-id'

/**
 * One app an agent has assigned, as the agent read (`GET /api/agents/{id}`, `tools`) gives it:
 * `id` is the catalogue id (null when the catalogue has no row for it), `name` the app name, and
 * `connected` whether the caller's workspace has it connected.
 */
export interface AgentAssignedTool {
  readonly id?: number | null
  readonly name: string
  readonly description?: string | null
  readonly icon?: string | null
  readonly provider?: string | null
  readonly connected?: boolean
}

/** One row of the tab: an app with the id the form saves for it. */
export interface PickerApp {
  readonly id: number
  /** The app name (GMAIL). */
  readonly name: string
  readonly displayName: string
  readonly description: string
  readonly logo?: string
  readonly provider: string
}

const PROVIDER = 'Composio'

function textOf(value: string | null | undefined): string | undefined {
  return typeof value === 'string' && value.trim() ? value.trim() : undefined
}

function isAssignedTool(value: unknown): value is AgentAssignedTool {
  const name = (value as { name?: unknown } | null)?.name
  return typeof name === 'string' && name !== ''
}

/** The agent's assigned tools from an agent read, or none when it has no list. */
export function agentToolsOf(agent: unknown): readonly AgentAssignedTool[] {
  const tools = (agent as { tools?: unknown } | null | undefined)?.tools
  if (!Array.isArray(tools)) return []
  return (tools as unknown[]).filter(isAssignedTool)
}

/** The ids a form starts with for an existing agent: each assigned app's catalogue id, or the
 * stable id of its name when the catalogue has no row for it (it was dropped before). */
export function assignedToolIds(agent: unknown): number[] {
  return agentToolsOf(agent).map((tool) => toolIdOf(tool))
}

/** An app the workspace has connected (`GET /api/tools/connected`) or the catalogue lists. */
export function listedPickerApp(app: ConnectedApp | CatalogueApp): PickerApp {
  return {
    id: toolIdOf({ id: app.id, name: app.app_name }),
    name: app.app_name,
    displayName: textOf(app.display_name) ?? app.app_name,
    description: textOf(app.description) ?? '',
    logo: textOf(app.logo_url),
    provider: PROVIDER,
  }
}

export function assignedPickerApp(tool: AgentAssignedTool): PickerApp {
  return {
    id: toolIdOf(tool),
    name: tool.name,
    displayName: tool.name,
    description: textOf(tool.description) ?? '',
    logo: textOf(tool.icon),
    provider: textOf(tool.provider) ?? PROVIDER,
  }
}
