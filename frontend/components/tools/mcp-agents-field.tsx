'use client'

import { useId } from 'react'
import { AlertCircle } from 'lucide-react'

import {
  formatAgentIdsError,
  parseAgentIdsInput,
  type McpWorkspaceAgent,
} from './mcp-connector-types'

/**
 * The MCP server form's agent list (PRD-295 MCP-Out): which agents may use the server's tools. An empty
 * list says so in words, so an example in the box is never taken for a value: a server saved with no
 * agent gives its tools to none.
 */

export const AGENTS_LABEL = 'Agents that may use this server'
export const AGENTS_HELP =
  "Saving gives each listed agent this server's tools, and takes them from an agent you remove from the list."
export const AGENTS_PLACEHOLDER = 'Type agent IDs, e.g. 12, 34'
export const NO_AGENTS_WARNING = 'No agents listed: no agent can use this server until you add one.'

interface Props {
  agentsInput: string
  agents?: readonly McpWorkspaceAgent[]
  onChange: (v: string) => void
  label?: string
  help?: string
  emptyWarning?: string
}

export function McpAgentsField({
  agentsInput,
  agents = [],
  onChange,
  label = AGENTS_LABEL,
  help = AGENTS_HELP,
  emptyWarning = NO_AGENTS_WARNING,
}: Props) {
  const inputId = useId()
  const { ids: selectedIds, invalidTokens } = parseAgentIdsInput(agentsInput)
  const hasInvalid = invalidTokens.length > 0
  const empty = !hasInvalid && selectedIds.length === 0

  const toggleAgent = (agentId: number, checked: boolean) => {
    const nextIds = checked
      ? [...selectedIds.filter((id) => id !== agentId), agentId]
      : selectedIds.filter((id) => id !== agentId)
    onChange([...nextIds.map(String), ...invalidTokens].join(', '))
  }

  return (
    <div className="space-y-1.5 text-xs">
      <label htmlFor={inputId} className="block font-medium">
        {label}
      </label>
      {agents.length > 0 && (
        <fieldset className="max-h-40 overflow-y-auto divide-y divide-border rounded-md border border-border bg-background">
          <legend className="sr-only">Workspace agents</legend>
          {agents.map((agent) => {
            const checked = selectedIds.includes(agent.id)
            return (
              <label
                key={agent.id}
                className="flex cursor-pointer items-center justify-between gap-2 px-2.5 py-1.5 hover:bg-muted/50"
              >
                <span className="flex items-center gap-2">
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={(e) => toggleAgent(agent.id, e.target.checked)}
                    aria-label={`${agent.name} (#${agent.id})`}
                  />
                  <span>{agent.name}</span>
                </span>
                <span className="rounded border border-border bg-muted px-1.5 py-0.5 font-mono text-[11px] text-muted-foreground">
                  #{agent.id}
                </span>
              </label>
            )
          })}
        </fieldset>
      )}
      <input
        id={inputId}
        type="text"
        value={agentsInput}
        onChange={(e) => onChange(e.target.value)}
        placeholder={AGENTS_PLACEHOLDER}
        aria-invalid={hasInvalid || empty}
        className={`w-full rounded-md border px-2 py-1.5 font-mono text-xs ${
          hasInvalid
            ? 'border-destructive bg-destructive/5 focus:outline-none focus:ring-1 focus:ring-destructive'
            : 'border-border bg-background'
        }`}
      />
      {hasInvalid && (
        <span role="alert" className="flex items-start gap-1.5 font-medium text-destructive">
          <AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span>{formatAgentIdsError(invalidTokens)}</span>
        </span>
      )}
      {empty && (
        <span role="alert" className="block font-medium text-warning">
          {emptyWarning}
        </span>
      )}
      <span className="block text-muted-foreground">{help}</span>
    </div>
  )
}
