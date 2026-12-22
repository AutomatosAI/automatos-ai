/**
 * PRD-296 Wave 4 — what `GET /api/sandboxes/status` answers.
 */

export interface SandboxSessionView {
  session_id: string
  task_id: string | null
  agent_id: number | null
  driver: string
  status: string
  repo: string | null
  branch_prefix: string | null
  image_ref: string
  egress_mode: string
  allow_write: boolean
  created_at: string | null
  expires_at: string | null
  destroyed_at: string | null
}

export interface SandboxAuditView {
  id: number
  action: string
  success: boolean
  error_message: string | null
  metadata: Record<string, unknown>
  created_at: string | null
}

export interface SandboxStatusView {
  allows_coding_sandboxes: boolean
  edition: string
  allowed_drivers: string[]
  registered_drivers: string[]
  default_driver: string
  allowed_images: string[]
  max_ttl_seconds: number
  max_concurrent_per_workspace: number
  policy_plane_mode: string
  git_proxy_configured: boolean
  runner_configured: boolean
  sessions: SandboxSessionView[]
  recent_audits: SandboxAuditView[]
}

export function isSandboxStatus(value: unknown): value is SandboxStatusView {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) return false
  const v = value as Partial<SandboxStatusView>
  return (
    typeof v.allows_coding_sandboxes === 'boolean'
    && typeof v.policy_plane_mode === 'string'
    && Array.isArray(v.registered_drivers)
    && Array.isArray(v.allowed_images)
    && Array.isArray(v.sessions)
    && Array.isArray(v.recent_audits)
  )
}

/** Whether an agent can start a sandbox on this install now. */
export function sandboxesReady(status: SandboxStatusView): boolean {
  return status.allows_coding_sandboxes && status.registered_drivers.length > 0 && status.runner_configured
}
