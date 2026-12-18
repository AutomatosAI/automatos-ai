'use client'

/**
 * The MCP server form's agent list (PRD-295 MCP-Out): which agents may use the server's tools. An empty
 * list says so in words, so an example in the box is never taken for a value: a server saved with no
 * agent gives its tools to none.
 */

export const AGENTS_LABEL = 'Agents that may use this server (agent IDs, comma-separated)'
export const AGENTS_HELP =
  "Saving gives each listed agent this server's tools, and takes them from an agent you remove from the list."
export const AGENTS_PLACEHOLDER = 'Type agent IDs, e.g. 12, 34'
export const NO_AGENTS_WARNING = 'No agents listed: no agent can use this server until you add one.'

interface Props {
  agentsInput: string
  onChange: (v: string) => void
}

export function McpAgentsField({ agentsInput, onChange }: Props) {
  const empty = agentsInput.trim() === ''
  return (
    <label className="space-y-1 text-xs">
      <span className="font-medium">{AGENTS_LABEL}</span>
      <input
        type="text"
        value={agentsInput}
        onChange={(e) => onChange(e.target.value)}
        placeholder={AGENTS_PLACEHOLDER}
        aria-invalid={empty}
        className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
      />
      {empty && <span role="alert" className="block font-medium text-warning">{NO_AGENTS_WARNING}</span>}
      <span className="block text-muted-foreground">{AGENTS_HELP}</span>
    </label>
  )
}
