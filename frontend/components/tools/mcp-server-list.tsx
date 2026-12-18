'use client'

import { useState } from 'react'
import { Pencil, RefreshCw, ShieldAlert, ShieldCheck, Trash2 } from 'lucide-react'

import type { McpServerView } from './mcp-connector-types'

/** The chip's hover text for a tool an admin marked "Only reads". */
const ONLY_READS_MARKED = 'Marked "Only reads" by an admin: runs without asking a person'

interface Props {
  servers: McpServerView[]
  busy: boolean
  onEdit: (srv: McpServerView) => void
  onRefreshTools: (name: string) => void
  onRemove: (name: string) => void
}

interface CardProps {
  srv: McpServerView
  busy: boolean
  confirming: boolean
  onEdit: (srv: McpServerView) => void
  onRefreshTools: (name: string) => void
  onRemoveClick: (name: string) => void
}

function McpServerCard({ srv, busy, confirming, onEdit, onRefreshTools, onRemoveClick }: CardProps) {
  return (
    <div className="space-y-2 rounded-lg border border-border p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <span className="text-sm font-medium">{srv.display_name}</span>
            <span className="rounded bg-muted px-1.5 py-0.5 font-mono text-[10px]">{srv.name}</span>
          </div>
          <div className="text-xs text-muted-foreground">
            {srv.endpoint_url} · {srv.effective_tool_count}/{srv.discovered_tool_count} tool(s) active ·{' '}
            <span className={srv.agents.length === 0 ? 'font-medium text-warning' : undefined}>
              {srv.agents.length === 0 ? 'no agents: no agent can use it' : `${srv.agents.length} agent(s)`}
            </span>
          </div>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={busy}
            onClick={() => onEdit(srv)}
            aria-label={`Edit MCP ${srv.name}`}
            className="inline-flex items-center gap-1 rounded-md border border-border px-2.5 py-1 text-xs hover:bg-muted"
          >
            <Pencil className="h-3 w-3" />
            Edit
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => onRefreshTools(srv.name)}
            className="inline-flex items-center gap-1 rounded-md border border-border px-2.5 py-1 text-xs hover:bg-muted"
          >
            <RefreshCw className="h-3 w-3" />
            Refresh Schemas
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => onRemoveClick(srv.name)}
            aria-label={confirming ? `Confirm remove MCP ${srv.name}` : `Remove MCP ${srv.name}`}
            className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs text-destructive hover:bg-destructive/10"
          >
            <Trash2 className="h-3 w-3" />
            {confirming ? 'Confirm?' : null}
          </button>
        </div>
      </div>
      {srv.tools.length > 0 && (
        <div className="flex flex-wrap gap-1.5 pt-1">
          {srv.tools.slice(0, 12).map((t) => (
            <span
              key={t.name}
              title={t.marked_read_only ? ONLY_READS_MARKED : undefined}
              className="inline-flex items-center gap-1 rounded-full border border-border px-2 py-0.5 text-[11px]"
            >
              {t.requires_confirmation ? (
                <ShieldAlert className="h-3 w-3 text-warning" />
              ) : (
                <ShieldCheck className="h-3 w-3 text-success" />
              )}
              {t.name} ({t.permission_level})
            </span>
          ))}
        </div>
      )}
    </div>
  )
}

export function McpServerList({ servers, busy, onEdit, onRefreshTools, onRemove }: Props) {
  const [confirmRemove, setConfirmRemove] = useState<string | null>(null)

  if (servers.length === 0) {
    return <p className="text-xs text-muted-foreground">No remote MCP servers registered yet.</p>
  }

  const handleRemoveClick = (name: string) => {
    if (confirmRemove !== name) {
      setConfirmRemove(name)
      return
    }
    setConfirmRemove(null)
    onRemove(name)
  }

  return (
    <div className="space-y-3">
      {servers.map((srv) => (
        <McpServerCard
          key={srv.name}
          srv={srv}
          busy={busy}
          confirming={confirmRemove === srv.name}
          onEdit={onEdit}
          onRefreshTools={onRefreshTools}
          onRemoveClick={handleRemoveClick}
        />
      ))}
    </div>
  )
}
