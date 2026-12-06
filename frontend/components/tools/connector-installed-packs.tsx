'use client'

import { useState } from 'react'
import { Play, Trash2 } from 'lucide-react'

import type { InstalledPackView } from './connector-types'

interface Props {
  packs: InstalledPackView[]
  busy: boolean
  dryRunArgs: string
  onDryRunArgsChange: (value: string) => void
  onDryRun: (pack: InstalledPackView) => void
  onRemove: (name: string) => void
}

export function ConnectorInstalledPacks({
  packs,
  busy,
  dryRunArgs,
  onDryRunArgsChange,
  onDryRun,
  onRemove,
}: Props) {
  const [confirmRemove, setConfirmRemove] = useState<string | null>(null)

  const handleRemoveClick = (name: string) => {
    if (confirmRemove !== name) {
      setConfirmRemove(name)
      return
    }
    setConfirmRemove(null)
    onRemove(name)
  }

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
          Installed Packs ({packs.length})
        </h3>
        {packs.length > 0 && (
          <input
            type="text"
            aria-label="Dry-run JSON arguments"
            value={dryRunArgs}
            onChange={(e) => onDryRunArgsChange(e.target.value)}
            placeholder='Dry-run args JSON e.g. {"owner":"org","repo":"app"}'
            className="w-72 rounded-md border border-border bg-background px-2 py-1 font-mono text-[11px]"
          />
        )}
      </div>
      {packs.length === 0 ? (
        <p className="text-xs text-muted-foreground">No custom connector packs installed yet.</p>
      ) : (
        <div className="space-y-2">
          {packs.map((pack) => (
            <div
              key={pack.name}
              className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border px-3 py-2.5"
            >
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span className="text-sm font-medium">{pack.title}</span>
                  <span className="rounded bg-muted px-1.5 py-0.5 font-mono text-[10px]">
                    {pack.schema?.endsWith('/v2') ? 'v2' : 'v1'} · {pack.auth_driver || 'generic_api'}
                  </span>
                </div>
                <div className="text-xs text-muted-foreground">
                  {pack.tools.length} tool(s) · {pack.agents.length} agent(s) assigned
                </div>
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => onDryRun(pack)}
                  className="inline-flex items-center gap-1 rounded-md border border-border px-2.5 py-1 text-xs hover:bg-muted"
                >
                  <Play className="h-3 w-3" />
                  Dry-run Read
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => handleRemoveClick(pack.name)}
                  aria-label={confirmRemove === pack.name ? `Confirm remove ${pack.name}` : `Remove ${pack.name}`}
                  className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs text-destructive hover:bg-destructive/10"
                >
                  <Trash2 className="h-3 w-3" />
                  {confirmRemove === pack.name ? 'Confirm?' : null}
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
