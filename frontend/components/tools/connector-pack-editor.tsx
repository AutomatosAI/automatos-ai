'use client'

import type { ConnectorConnectionView } from './connector-types'

interface Props {
  connections: ConnectorConnectionView[]
  packJson: string
  selectedCredId: string
  agentIdsInput: string
  busy: boolean
  onPackJsonChange: (value: string) => void
  onSelectedCredChange: (value: string) => void
  onAgentIdsChange: (value: string) => void
  onInstall: () => void
  onCancel: () => void
}

export function ConnectorPackEditor({
  connections,
  packJson,
  selectedCredId,
  agentIdsInput,
  busy,
  onPackJsonChange,
  onSelectedCredChange,
  onAgentIdsChange,
  onInstall,
  onCancel,
}: Props) {
  return (
    <div className="space-y-3 rounded-lg border border-border bg-background p-4">
      <div className="grid gap-3 sm:grid-cols-2">
        <label className="space-y-1 text-xs">
          <span className="font-medium">Connection Credential</span>
          <select
            aria-label="Connection Credential"
            value={selectedCredId}
            onChange={(e) => onSelectedCredChange(e.target.value)}
            className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
          >
            <option value="">Select a credential…</option>
            {connections.map((c) => (
              <option key={c.id} value={String(c.id)}>
                {c.name} ({c.driver})
              </option>
            ))}
          </select>
        </label>
        <label className="space-y-1 text-xs">
          <span className="font-medium">Assigned Agent IDs (comma-separated)</span>
          <input
            type="text"
            value={agentIdsInput}
            onChange={(e) => onAgentIdsChange(e.target.value)}
            placeholder="e.g. 1, 2"
            className="w-full rounded-md border border-border bg-background px-2 py-1.5 text-xs"
          />
        </label>
      </div>
      <label className="block space-y-1 text-xs">
        <span className="font-medium">Pack JSON (v1 or v2)</span>
        <textarea
          aria-label="Pack JSON"
          rows={8}
          value={packJson}
          onChange={(e) => onPackJsonChange(e.target.value)}
          placeholder='{"schema": "automatos-partner-pack/v2", ...}'
          className="w-full rounded-md border border-border bg-background p-2 font-mono text-xs"
        />
      </label>
      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          disabled={busy}
          onClick={onInstall}
          className="rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground disabled:opacity-50"
        >
          {busy ? 'Saving…' : 'Save & Install Pack'}
        </button>
        <button
          type="button"
          disabled={busy}
          onClick={onCancel}
          className="rounded-md border border-border px-3 py-1.5 text-xs font-medium text-foreground hover:bg-muted disabled:opacity-50"
        >
          Cancel
        </button>
      </div>
    </div>
  )
}
