'use client'

import { useCallback, useEffect, useRef, useState } from 'react'
import { AlertTriangle, Download, Sparkles, Trash2, Upload } from 'lucide-react'
import { toast } from 'sonner'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import {
  deleteTrajectory,
  downloadPersistedTrajectory,
  extractTrajectoryLearnings,
  getTrajectoryAnalytics,
  importTrajectoryPayload,
  listTrajectories,
  type ExtractLearningsResponse,
  type TrajectoryAnalyticsResponse,
  type TrajectoryImportFormat,
  type TrajectorySummary,
} from '@/lib/api/trajectories'

const MAX_CLIENT_UPLOAD_BYTES = 10 * 1024 * 1024
const FORMAT_OPTIONS: readonly { value: TrajectoryImportFormat; label: string }[] = [
  { value: 'auto', label: 'Auto-detect' },
  { value: 'atif', label: 'ATIF v2.0 (.atif.jsonl)' },
  { value: 'claude-code', label: 'Claude Code' },
  { value: 'antigravity-cli', label: 'Antigravity CLI' },
  { value: 'codex', label: 'Codex CLI' },
  { value: 'cursor-cli', label: 'Cursor CLI' },
  { value: 'otel', label: 'OpenTelemetry JSON' },
]

function pct(rate: number): string {
  return `${(rate * 100).toFixed(1)}%`
}

function statusVariant(status: string): 'default' | 'secondary' | 'destructive' | 'outline' {
  if (status === 'completed') return 'secondary'
  if (status === 'failed' || status === 'interrupted') return 'destructive'
  return 'outline'
}

function AnalyticsCards({ analytics }: { readonly analytics: TrajectoryAnalyticsResponse | null }) {
  const summary = analytics?.summary
  const rollup = analytics?.token_cost_rollup
  return (
    <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
      <div className="rounded-lg border border-border bg-card p-3 min-w-0">
        <p className="text-xs text-muted-foreground">Trajectories</p>
        <p className="mt-1 text-xl font-semibold">{summary?.total_trajectories ?? 0}</p>
      </div>
      <div className="rounded-lg border border-border bg-card p-3 min-w-0">
        <p className="text-xs text-muted-foreground">Action Failure Rate</p>
        <p className="mt-1 text-xl font-semibold">{pct(summary?.overall_failure_rate ?? 0)}</p>
      </div>
      <div className="rounded-lg border border-border bg-card p-3 min-w-0">
        <p className="text-xs text-muted-foreground">Interrupted / Crashed</p>
        <p className="mt-1 text-xl font-semibold">{summary?.interrupted_trajectories ?? 0}</p>
      </div>
      <div className="rounded-lg border border-border bg-card p-3 min-w-0">
        <p className="text-xs text-muted-foreground">Est. Cost (USD)</p>
        <p className="mt-1 text-xl font-semibold">${(rollup?.total_cost_usd ?? 0).toFixed(4)}</p>
      </div>
    </div>
  )
}

function RuntimeBreakdown({ analytics }: { readonly analytics: TrajectoryAnalyticsResponse | null }) {
  if (!analytics || analytics.by_runtime.length === 0) return null
  return (
    <div className="rounded-lg border border-border bg-card p-3 space-y-2">
      <p className="text-xs font-medium text-muted-foreground">By Runtime</p>
      <div className="flex flex-wrap gap-2">
        {analytics.by_runtime.map((rt) => (
          <div key={rt.source_runtime} className="rounded-md border border-border px-2.5 py-1.5 text-xs flex flex-wrap items-center gap-2">
            <span className="font-medium">{rt.source_runtime}</span>
            <span className="text-muted-foreground">{rt.trajectory_count} runs</span>
            <span className="text-muted-foreground">fail {pct(rt.failure_rate)}</span>
          </div>
        ))}
      </div>
    </div>
  )
}

function AnalyticsSection({
  analytics,
  runtimeFilter,
  onRuntimeChange,
}: {
  readonly analytics: TrajectoryAnalyticsResponse | null
  readonly runtimeFilter: string
  readonly onRuntimeChange: (value: string) => void
}) {
  return (
    <section aria-label="Cross-runtime trajectory analytics" className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <h2 className="text-sm font-semibold">Cross-Runtime Analytics</h2>
          {analytics && <Badge variant="outline" className="text-xs">Engine: {analytics.engine}</Badge>}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <label htmlFor="runtime-filter" className="sr-only">Filter by runtime</label>
          <select
            id="runtime-filter"
            value={runtimeFilter}
            onChange={(e) => onRuntimeChange(e.target.value)}
            className="h-8 rounded-md border border-input bg-background px-2 text-xs"
          >
            <option value="">All runtimes</option>
            <option value="automatos">automatos</option>
            <option value="claude-code">claude-code</option>
            <option value="antigravity-cli">antigravity-cli</option>
            <option value="codex">codex</option>
            <option value="cursor-cli">cursor-cli</option>
            <option value="otel">otel</option>
          </select>
        </div>
      </div>
      <AnalyticsCards analytics={analytics} />
      <RuntimeBreakdown analytics={analytics} />
    </section>
  )
}

function ImportDropzone({
  importing,
  onPickFile,
}: {
  readonly importing: boolean
  readonly onPickFile: (file: File) => void
}) {
  const [dragActive, setDragActive] = useState(false)
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  return (
    <div
      role="region"
      aria-label="Drop transcript file here"
      onDragOver={(e) => { e.preventDefault(); setDragActive(true) }}
      onDragLeave={() => setDragActive(false)}
      onDrop={(e) => {
        e.preventDefault()
        setDragActive(false)
        const file = e.dataTransfer?.files?.[0]
        if (file) onPickFile(file)
      }}
      className={`rounded-lg border-2 border-dashed p-5 text-center transition-colors ${
        dragActive ? 'border-primary bg-primary/5' : 'border-border'
      }`}
    >
      <Upload className="w-5 h-5 mx-auto mb-2 text-muted-foreground" aria-hidden="true" />
      <p className="text-xs text-muted-foreground mb-2">Drag and drop a .jsonl or .json transcript here, or pick a file.</p>
      <input
        ref={fileInputRef}
        type="file"
        accept=".jsonl,.json,.txt,.ndjson"
        aria-label="Choose transcript file"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0]
          if (file) onPickFile(file)
          e.target.value = ''
        }}
      />
      <Button type="button" variant="outline" size="sm" disabled={importing} onClick={() => fileInputRef.current?.click()}>
        {importing ? 'Importing…' : 'Choose Transcript File'}
      </Button>
    </div>
  )
}

function ImportSection({
  format,
  title,
  importing,
  onFormatChange,
  onTitleChange,
  onPickFile,
}: {
  readonly format: TrajectoryImportFormat
  readonly title: string
  readonly importing: boolean
  readonly onFormatChange: (v: TrajectoryImportFormat) => void
  readonly onTitleChange: (v: string) => void
  readonly onPickFile: (file: File) => void
}) {
  return (
    <section aria-label="Import external CLI transcript" className="rounded-lg border border-border bg-card p-4 space-y-3">
      <div>
        <h2 className="text-sm font-semibold">Import External CLI Transcript</h2>
        <p className="text-xs text-muted-foreground">
          Drop a Claude Code, Antigravity CLI, Codex, Cursor CLI, OpenTelemetry, or ATIF v2.0 file (redacted fail-closed).
        </p>
      </div>
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <div>
          <label htmlFor="import-format" className="block text-xs text-muted-foreground mb-1">Format</label>
          <select
            id="import-format"
            value={format}
            onChange={(e) => onFormatChange(e.target.value as TrajectoryImportFormat)}
            className="w-full h-9 rounded-md border border-input bg-background px-2.5 text-xs"
          >
            {FORMAT_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>{opt.label}</option>
            ))}
          </select>
        </div>
        <div>
          <label htmlFor="import-title" className="block text-xs text-muted-foreground mb-1">Optional Title</label>
          <Input
            id="import-title"
            value={title}
            onChange={(e) => onTitleChange(e.target.value)}
            placeholder="e.g. Claude Code auth refactor session"
            className="h-9 text-xs"
            maxLength={200}
          />
        </div>
      </div>
      <ImportDropzone importing={importing} onPickFile={onPickFile} />
    </section>
  )
}

function ExtractedBanner({ extracted }: { readonly extracted: ExtractLearningsResponse | null }) {
  if (!extracted) return null
  return (
    <section aria-label="Extracted learnings summary" className="rounded-lg border border-border bg-muted/40 p-3 space-y-2">
      <p className="text-xs font-semibold">
        HARNESS Compound Bridge — {extracted.proposals.length} candidate(s), {extracted.persisted_learning_ids.length} queued
      </p>
      {extracted.proposals.map((p) => (
        <div key={p.fingerprint} className="text-xs flex flex-wrap items-center gap-2">
          <Badge variant="outline">{p.decision}</Badge>
          <span className="font-medium break-words">{p.title}</span>
          <span className="text-muted-foreground">({p.target_artifact})</span>
        </div>
      ))}
    </section>
  )
}

function TrajectoryCard({
  item,
  extracting,
  onExtract,
  onDelete,
}: {
  readonly item: TrajectorySummary
  readonly extracting: boolean
  readonly onExtract: (id: string) => void
  readonly onDelete: (id: string) => void
}) {
  return (
    <article className="rounded-lg border border-border bg-card p-3.5 space-y-2.5 min-w-0">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0 space-y-1">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-sm font-medium break-words">{item.title || item.id}</span>
            <Badge variant={statusVariant(item.status)} className="text-[11px]">{item.status}</Badge>
            <Badge variant="outline" className="text-[11px]">{item.source_runtime}</Badge>
          </div>
          <p className="text-xs text-muted-foreground break-words">
            {item.source_kind} · {item.step_count} steps · {item.action_count} actions ({item.failed_action_count} failed) · {item.input_tokens + item.output_tokens} tok
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-1.5 shrink-0">
          <Button type="button" variant="outline" size="sm" onClick={() => void downloadPersistedTrajectory(item.id).catch((e) => toast.error(e.message))}>
            <Download className="w-3.5 h-3.5 mr-1" aria-hidden="true" />
            ATIF
          </Button>
          <Button type="button" variant="outline" size="sm" disabled={extracting} onClick={() => onExtract(item.id)}>
            <Sparkles className="w-3.5 h-3.5 mr-1" aria-hidden="true" />
            {extracting ? 'Extracting…' : 'Extract Learnings'}
          </Button>
          <Button type="button" variant="ghost" size="sm" aria-label={`Delete trajectory ${item.title || item.id}`} onClick={() => onDelete(item.id)}>
            <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
          </Button>
        </div>
      </div>
      {item.interrupted_actions.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5 pt-1 border-t border-border/60">
          <span className="inline-flex items-center gap-1 text-[11px] font-medium text-destructive">
            <AlertTriangle className="w-3 h-3" aria-hidden="true" />
            Interrupted actions:
          </span>
          {item.interrupted_actions.map((act, idx) => (
            <Badge key={`${item.id}-int-${idx}`} variant="destructive" className="text-[11px]">
              {act.name || act.action_name || act.kind || act.action_id || 'crashed'}
            </Badge>
          ))}
        </div>
      )}
    </article>
  )
}

function useTrajectoryActions(
  format: TrajectoryImportFormat,
  title: string,
  setTitle: (v: string) => void,
  refresh: () => Promise<void>,
) {
  const [importing, setImporting] = useState(false)
  const [extractingId, setExtractingId] = useState<string | null>(null)
  const [lastExtracted, setLastExtracted] = useState<ExtractLearningsResponse | null>(null)

  const handleFileImport = useCallback(async (file: File) => {
    if (file.size > MAX_CLIENT_UPLOAD_BYTES) { toast.error('Transcript file exceeds 10 MB limit'); return }
    setImporting(true)
    try {
      const created = await importTrajectoryPayload(await file.text(), { format, title: title.trim() || file.name })
      toast.success(`Imported ${created.source_runtime} trajectory (${created.step_count} steps)`)
      setTitle('')
      await refresh()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : 'Import failed')
    } finally { setImporting(false) }
  }, [format, title, setTitle, refresh])

  const handleExtract = useCallback(async (trajectoryId: string) => {
    setExtractingId(trajectoryId)
    try {
      const res = await extractTrajectoryLearnings(trajectoryId)
      setLastExtracted(res)
      toast.success(res.persisted_learning_ids.length > 0 ? `Extracted ${res.persisted_learning_ids.length} learning proposal(s) to Lessons queue` : `Evaluated ${res.proposals.length} diagnostic candidate(s)`)
    } catch (err) { toast.error(err instanceof Error ? err.message : 'Unable to extract learnings') } finally { setExtractingId(null) }
  }, [])

  const handleDelete = useCallback(async (trajectoryId: string) => {
    try { await deleteTrajectory(trajectoryId); toast.success('Trajectory deleted'); await refresh() } catch (err) { toast.error(err instanceof Error ? err.message : 'Delete failed') }
  }, [refresh])

  return { importing, extractingId, lastExtracted, handleFileImport, handleExtract, handleDelete }
}

export function PdlcTrajectoriesPanel() {
  const [items, setItems] = useState<readonly TrajectorySummary[]>([])
  const [analytics, setAnalytics] = useState<TrajectoryAnalyticsResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [runtimeFilter, setRuntimeFilter] = useState('')
  const [format, setFormat] = useState<TrajectoryImportFormat>('auto')
  const [title, setTitle] = useState('')

  const refresh = useCallback(async () => {
    setLoading(true); setError(null)
    try {
      const filter = runtimeFilter ? { source_runtime: runtimeFilter } : undefined
      const [listRes, analyticsRes] = await Promise.all([listTrajectories({ ...filter, limit: 50 }), getTrajectoryAnalytics(filter)])
      setItems(listRes.items); setAnalytics(analyticsRes)
    } catch (err) { setError(err instanceof Error ? err.message : 'Failed to load trajectories') } finally { setLoading(false) }
  }, [runtimeFilter])

  useEffect(() => { void refresh() }, [refresh])
  const acts = useTrajectoryActions(format, title, setTitle, refresh)

  return (
    <div className="space-y-6 pb-20 min-w-0">
      <AnalyticsSection analytics={analytics} runtimeFilter={runtimeFilter} onRuntimeChange={setRuntimeFilter} />
      <ImportSection format={format} title={title} importing={acts.importing} onFormatChange={setFormat} onTitleChange={setTitle} onPickFile={(f) => void acts.handleFileImport(f)} />
      <ExtractedBanner extracted={acts.lastExtracted} />
      <section aria-label="Workspace trajectories" className="space-y-3">
        <h2 className="text-sm font-semibold">Persisted &amp; Imported Trajectories</h2>
        {error && <div className="rounded-lg border border-destructive/40 bg-destructive/5 p-3 text-xs text-destructive">{error}</div>}
        {loading ? (
          <p className="text-xs text-muted-foreground">Loading trajectories…</p>
        ) : items.length === 0 ? (
          <div className="rounded-lg border border-border bg-card p-6 text-center text-xs text-muted-foreground">
            No trajectories stored yet. Export a Mission/PDLC run or import a CLI transcript above.
          </div>
        ) : (
          <div className="space-y-2.5">
            {items.map((item) => (
              <TrajectoryCard key={item.id} item={item} extracting={acts.extractingId === item.id} onExtract={(id) => void acts.handleExtract(id)} onDelete={(id) => void acts.handleDelete(id)} />
            ))}
          </div>
        )}
      </section>
    </div>
  )
}
