/** An agent as the chat's picker reads it, and what kind of partner it is. */
export interface Agent {
  id: number
  name: string
  agent_type: string
  description: string
  status: string
  skills?: Array<{ id: string; name: string }>
  agent_model_config?: {
    model_id?: string
    provider?: string
  }
  model_config?: { model_id?: string } | null // Legacy fallback
  is_default: boolean
  tags: string[]
  tools?: Array<{
    id: number
    name: string
    icon?: string
  }>
  // PRD-67: System agent fields
  is_system_agent?: boolean
  slug?: string
  required_role?: string
  /** PRD-234: `runtime: 'cli'` marks a session agent (the operator's own Claude Code). */
  configuration?: { runtime?: string | null } | null
}

/** PRD-67: the platform's own builder, listed for admins under its own group. */
export const AUTO_CTO_SLUG = 'auto-cto'

/** PRD-239: a session agent (runtime: cli) opens in the Runtime Canvas: you talk to it in the terminal. */
export const isSessionAgent = (agent?: Agent | null): boolean => agent?.configuration?.runtime === 'cli'
