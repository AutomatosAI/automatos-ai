'use client'

/**
 * PRD-273 US-273-08 — Preview panel rendered before confirming a workspace import:
 * source summary, category counts & checkboxes, unresolved items, and Reconnect list preview.
 */
import { AlertTriangle, Loader2, Plug } from 'lucide-react'

import { Button } from '@/components/ui/button'
import type { MoveCategoryId, WorkspaceImportPreview } from '@/lib/workspace-move/api'
import { categoryLabel } from './copy'

interface ImportPreviewPanelProps {
  readonly preview: WorkspaceImportPreview
  readonly selectedCategories: ReadonlySet<MoveCategoryId>
  readonly previewing: boolean
  readonly importing: boolean
  readonly onToggleCategory: (id: MoveCategoryId) => void
  readonly onConfirmImport: () => void
  readonly onUnlock: () => void
}

export function ImportPreviewPanel({
  preview,
  selectedCategories,
  previewing,
  importing,
  onToggleCategory,
  onConfirmImport,
  onUnlock,
}: ImportPreviewPanelProps) {
  const { apps, channels } = preview.reconnect
  return (
    <div className="mt-4 rounded-md border border-border bg-muted/20 p-3.5 text-[13px]" data-testid="import-preview">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <span className="font-medium text-foreground">{preview.source.workspace_name}</span>
        <span className="text-xs text-muted-foreground">
          {preview.source.edition ? `From ${preview.source.edition}` : 'Workspace archive'}
          {preview.exported_at ? ` · ${preview.exported_at.slice(0, 10)}` : ''}
        </span>
      </div>

      {preview.passphrase_required && (
        <div className="mt-3 rounded-md border border-amber-500/30 bg-amber-500/10 p-2.5 text-xs" data-testid="import-passphrase-prompt">
          <p className="m-0 font-medium text-foreground">This archive is encrypted.</p>
          <p className="mt-1 text-muted-foreground">
            Enter its passphrase above and unlock to verify contents and inspect unresolved items.
          </p>
          <Button
            type="button" size="sm" variant="outline" className="mt-2"
            disabled={previewing} onClick={onUnlock} data-testid="import-unlock-btn"
          >
            {previewing && <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" />}
            Unlock &amp; verify
          </Button>
        </div>
      )}

      <div className="mt-3 flex flex-col gap-1.5" data-testid="import-preview-counts">
        {preview.categories.map((cat) => {
          const rows = preview.counts.rows[cat] ?? 0
          const locked = cat === 'auto'
          return (
            <label key={cat} className="flex items-center justify-between gap-2 text-xs">
              <span className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={selectedCategories.has(cat)}
                  disabled={locked || importing || previewing}
                  onChange={() => onToggleCategory(cat)}
                  data-testid={`import-category-${cat}`}
                />
                <span className="font-medium text-foreground">{categoryLabel(cat)}</span>
              </span>
              <span className="text-muted-foreground">{rows} rows</span>
            </label>
          )
        })}
        <div className="mt-1 flex flex-wrap gap-3 text-xs text-muted-foreground">
          <span>Files: {preview.counts.files}</span>
          <span>Durable memories: {preview.counts.durable_memory}</span>
          <span>Field memories: {preview.counts.field_memory}</span>
        </div>
      </div>

      {preview.unresolved.length > 0 && (
        <div className="mt-3 rounded-md border border-amber-500/30 bg-amber-500/10 p-2.5 text-xs" data-testid="import-unresolved-list">
          <p className="m-0 flex items-center gap-1.5 font-medium text-foreground">
            <AlertTriangle className="h-3.5 w-3.5" />
            Not available on this install ({preview.unresolved.length})
          </p>
          <ul className="mt-1.5 list-disc space-y-0.5 pl-4 text-muted-foreground">
            {preview.unresolved.map((item) => (
              <li key={`${item.kind}:${item.name}`}>
                <span className="font-medium text-foreground">{item.name}</span> ({item.kind})
                {item.detail ? ` — ${item.detail}` : ''}
              </li>
            ))}
          </ul>
        </div>
      )}

      {(apps.length > 0 || channels.length > 0) && (
        <div className="mt-3 rounded-md border border-border bg-background/60 p-2.5 text-xs" data-testid="import-preview-reconnect">
          <p className="m-0 flex items-center gap-1.5 font-medium text-foreground">
            <Plug className="h-3.5 w-3.5" />
            You will need to reconnect
          </p>
          {apps.length > 0 && <p className="mt-1 text-muted-foreground">Apps: {apps.join(', ')}</p>}
          {channels.length > 0 && <p className="mt-0.5 text-muted-foreground">Channels: {channels.join(', ')}</p>}
        </div>
      )}

      {!preview.passphrase_required && (
        <div className="mt-3">
          <Button type="button" disabled={importing || previewing} onClick={onConfirmImport} data-testid="import-confirm-btn">
            Import workspace
          </Button>
        </div>
      )}
    </div>
  )
}
