/**
 * Shared types and helpers for Custom Connectors UI (PRD-295 Wave 1 · S1.3).
 */

export interface PackOperationDetail {
  tool?: string
  name: string
  method: string
  path: string
  risk: 'read' | 'external_write' | 'destructive'
  requires_confirmation: boolean
}

export interface PackToolInfo {
  name: string
  description: string
  scope?: string
  operations: string[]
}

export interface PackAgentDetail {
  id: number
  name: string
  reaching: boolean
}

export interface InstalledPackView {
  name: string
  title: string
  version: string
  schema?: string
  auth_driver?: string
  description: string
  credential_id: number | null
  credential_name?: string | null
  credential_missing?: boolean
  module_id?: string | null
  module_name?: string | null
  pack?: Record<string, unknown> | null
  agents: number[]
  /** Workflows of the workspace may use the checks that the pack offers. */
  workflows?: boolean
  checks?: string[]
  agent_details?: PackAgentDetail[]
  not_reaching_agents?: Array<{ id: number; name: string }>
  tools: PackToolInfo[]
  operation_details?: PackOperationDetail[]
}

export interface ConnectorConnectionView {
  id: number
  name: string
  driver: string
  driver_label: string
  pack_compatible?: boolean
  health: 'connected' | 'failed' | 'expired' | 'needs_test' | 'disabled'
  test_status?: string | null
  test_message?: string | null
}

export interface StarterPackView {
  id: string
  name: string
  title: string
  version: string
  schema: string
  auth_driver: string
  description: string
  pack: Record<string, unknown>
}

export const HEALTH_BADGE: Record<
  ConnectorConnectionView['health'],
  { label: string; cls: string }
> = {
  connected: { label: 'Connected', cls: 'bg-success/15 text-success' },
  failed: { label: 'Failed', cls: 'bg-destructive/15 text-destructive' },
  expired: { label: 'Expired', cls: 'bg-destructive/15 text-destructive' },
  needs_test: { label: 'Not tested', cls: 'bg-warning/15 text-warning' },
  disabled: { label: 'Disabled', cls: 'bg-muted text-muted-foreground' },
}

export function buildGitHubAppManifest(origin: string): string {
  return JSON.stringify({
    name: 'Automatos PDLC Connector',
    url: origin || 'http://localhost:3000',
    public: false,
    default_permissions: {
      contents: 'write',
      issues: 'write',
      pull_requests: 'write',
      checks: 'read',
      metadata: 'read',
    },
    default_events: ['issues', 'pull_request', 'check_suite'],
  })
}
