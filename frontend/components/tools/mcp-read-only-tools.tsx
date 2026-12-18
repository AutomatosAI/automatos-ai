'use client'

/**
 * "Only reads" (PRD-295 MCP-Out): beside each pinned tool, a tick an admin gives a tool that changes
 * nothing. Many MCP servers mark none of their tools as read-only, so every call waits for a person;
 * a ticked tool runs without asking. The server refuses a tick on a tool that is not pinned, so only
 * pinned tools are listed here (`pinnedToolsOf`).
 */
import { pinnedToolsOf } from './mcp-connector-types'

export const ONLY_READS_LABEL = 'Only reads'
export const ONLY_READS_HELP =
  'A ticked tool runs without asking a person first, and a product chatting with the agent through a server key can run it too. Tick it only for tools that change nothing, such as search, look up or list.'

interface Props {
  allowToolsInput: string
  readOnlyTools: readonly string[]
  onChange: (next: string[]) => void
}

export function McpReadOnlyTools({ allowToolsInput, readOnlyTools, onChange }: Props) {
  const pinned = pinnedToolsOf(allowToolsInput)
  if (pinned.length === 0) return null
  const toggle = (tool: string, ticked: boolean) =>
    onChange(ticked ? [...readOnlyTools.filter((t) => t !== tool), tool] : readOnlyTools.filter((t) => t !== tool))
  return (
    <fieldset className="space-y-1.5 text-xs">
      <legend className="font-medium">{ONLY_READS_LABEL}</legend>
      <p className="text-muted-foreground">{ONLY_READS_HELP}</p>
      <div className="flex flex-wrap gap-x-4 gap-y-1">
        {pinned.map((tool) => (
          <label key={tool} className="flex items-center gap-1.5">
            <input
              type="checkbox"
              checked={readOnlyTools.includes(tool)}
              onChange={(e) => toggle(tool, e.target.checked)}
              aria-label={`${tool}: ${ONLY_READS_LABEL}`}
            />
            <span className="font-mono">{tool}</span>
          </label>
        ))}
      </div>
    </fieldset>
  )
}
