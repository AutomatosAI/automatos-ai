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

export interface McpWorkspaceAgent {
  id: number
  name: string
}

export interface ParsedAgentIds {
  ids: number[]
  invalidTokens: string[]
}

const POSITIVE_AGENT_ID_RE = /^[1-9]\d*$/

/** The pinned tool names typed in the form's comma-separated allow_tools field, without repeats. */
export function pinnedToolsOf(allowToolsInput: string): string[] {
  return [...new Set(allowToolsInput.split(',').map((s) => s.trim()).filter(Boolean))]
}

/** Split comma-separated agent input into unique positive integer IDs and any invalid non-empty tokens. */
export function parseAgentIdsInput(raw: string): ParsedAgentIds {
  const ids: number[] = []
  const invalidTokens: string[] = []
  const seenIds = new Set<number>()
  const seenInvalid = new Set<string>()
  for (const token of raw.split(',').map((s) => s.trim()).filter(Boolean)) {
    if (POSITIVE_AGENT_ID_RE.test(token)) {
      const id = Number(token)
      if (!seenIds.has(id)) {
        seenIds.add(id)
        ids.push(id)
      }
    } else if (!seenInvalid.has(token)) {
      seenInvalid.add(token)
      invalidTokens.push(token)
    }
  }
  return { ids, invalidTokens }
}

/** Human-readable validation message naming invalid agent tokens. */
export function formatAgentIdsError(invalidTokens: readonly string[]): string {
  const label = invalidTokens.length === 1 ? 'Invalid agent ID' : 'Invalid agent IDs'
  return `${label}: ${invalidTokens.join(', ')}. Enter positive numeric IDs or select agents above.`
}
