/**
 * Shared types (and the pinned-tools parse) for Remote & In-VPC MCP Servers UI (PRD-295 Wave 2 · S2.2).
 */

export interface McpToolPreview {
  name: string
  full_name: string
  description: string
  permission_level: 'read' | 'external_write' | 'destructive'
  requires_confirmation: boolean
  allowed: boolean
  /** An admin ticked "Only reads": the tool runs without asking a person. */
  marked_read_only: boolean
}

export interface McpServerView {
  name: string
  display_name: string
  endpoint_url: string
  credential_id: number | null
  allow_tools: string[]
  max_tools: number
  trust_read_only_hints: boolean
  /** The pinned tools an admin marked "Only reads". */
  read_only_tools: string[]
  agents: number[]
  discovered_tool_count: number
  effective_tool_count: number
  tools: McpToolPreview[]
}

/** The pinned tool names typed in the form's comma-separated allow_tools field, without repeats. */
export function pinnedToolsOf(allowToolsInput: string): string[] {
  return [...new Set(allowToolsInput.split(',').map((s) => s.trim()).filter(Boolean))]
}
