'use client'

import { useState } from 'react'
import { Pencil, RefreshCw, ShieldAlert, ShieldCheck, Trash2 } from 'lucide-react'

import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { REMOVE_SERVER_LINE, removeServerTitle } from './developer-copy'
import type { McpServerView } from './mcp-connector-types'

/** The chip's hover text for a tool an admin marked "Only reads". */
const ONLY_READS_MARKED = 'Marked "Only reads" by an admin: runs without asking a person'

interface Props {
  servers: McpServerView[]
  busy: boolean
  onEdit: (srv: McpServerView) => void
  onRefreshTools: (name: string) => void
  /** Rejects when it was refused, after saying so. */
  onRemove: (name: string) => Promise<void>
}

interface CardProps {
  srv: McpServerView
  busy: boolean
  onEdit: (srv: McpServerView) => void
  onRefreshTools: (name: string) => void
  onAskRemove: (srv: McpServerView) => void
}

function McpServerCard({ srv, busy, onEdit, onRefreshTools, onAskRemove }: CardProps) {
  return (
    <div className="space-y-2 rounded-lg border border-border p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-sm font-medium">{srv.display_name}</span>
            <span className="rounded bg-muted px-1.5 py-0.5 font-mono text-[10px]">{srv.name}</span>
          </div>
          <div className="text-xs text-muted-foreground [overflow-wrap:anywhere]">
            {srv.endpoint_url} · {srv.effective_tool_count}/{srv.discovered_tool_count} tool(s) active ·{' '}
            <span className={srv.agents.length === 0 ? 'font-medium text-warning' : undefined}>
              {srv.agents.length === 0 ? 'no agents: no agent can use it' : `${srv.agents.length} agent(s)`}
            </span>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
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
            onClick={() => onAskRemove(srv)}
            aria-label={`Remove MCP ${srv.name}`}
            className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs text-destructive hover:bg-destructive/10"
          >
            <Trash2 className="h-3 w-3" />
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
  const [removing, setRemoving] = useState<McpServerView | null>(null)

  return (
    <div className="space-y-3">
      {servers.map((srv) => (
        <McpServerCard
          key={srv.name}
          srv={srv}
          busy={busy}
          onEdit={onEdit}
          onRefreshTools={onRefreshTools}
          onAskRemove={setRemoving}
        />
      ))}
      {removing && (
        <DeleteConfirmation
          open
          onOpenChange={(next) => !next && setRemoving(null)}
          title={removeServerTitle(removing.display_name)}
          description={REMOVE_SERVER_LINE}
          confirmLabel="Remove"
          onConfirm={() => onRemove(removing.name)}
        />
      )}
    </div>
  )
}
