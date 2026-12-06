/**
 * Shared types for Remote & In-VPC MCP Servers UI (PRD-295 Wave 2 · S2.2).
 */

export interface McpToolPreview {
  name: string
  full_name: string
  description: string
  permission_level: 'read' | 'external_write' | 'destructive'
  requires_confirmation: boolean
  allowed: boolean
}

export interface McpServerView {
  name: string
  display_name: string
  endpoint_url: string
  credential_id: number | null
  allow_tools: string[]
  max_tools: number
  trust_read_only_hints: boolean
  agents: number[]
  discovered_tool_count: number
  effective_tool_count: number
  tools: McpToolPreview[]
}
