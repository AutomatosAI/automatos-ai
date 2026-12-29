'use client'

import { useState } from 'react'

import { StatusBadge, type StatusVariant } from '@/components/shared'
import { Button } from '@/components/ui/button'
import type { PdlcAcademyDrill, PdlcCompoundLearning } from '@/lib/api/pdlc-compound'

function pickNliRelation(verdicts: readonly unknown[]): string {
  const relations = verdicts
    .filter((v): v is Record<string, unknown> => Boolean(v && typeof v === 'object'))
    .map((v) => String(v.relation ?? '').trim().toLowerCase())
    .filter(Boolean)
  if (relations.includes('contradicts')) return 'contradicts'
  if (relations.includes('entails')) return 'entails'
  return relations[0] ?? 'evaluated'
}

export function formatStageB2(nli: PdlcCompoundLearning['stage_b2_nli']): string | null {
  if (!nli) return null
  if (typeof nli === 'string') return nli.trim() || null
  const status = String(nli.status ?? '').trim().toLowerCase()
  if (status === 'evaluated' && Array.isArray(nli.verdicts)) {
    return pickNliRelation(nli.verdicts)
  }
  return status || 'present'
}

export function formatStageBLabel(item: PdlcCompoundLearning): string {
  const b1 = item.stage_b1_decision ?? '—'
  const b2 = formatStageB2(item.stage_b2_nli)
  return b2 ? `B1:${b1} · B2:${b2}` : `B1:${b1}`
}

export function stageBVariant(item: PdlcCompoundLearning): StatusVariant {
  if (item.decision === 'ACCEPT') return 'success'
  if (item.decision === 'SUPERSEDE_REQUIRED') return 'warning'
  if (item.decision === 'REJECT') return 'error'
  return 'neutral'
}

export function isSafeHttpUrl(url: string | null | undefined): boolean {
  if (!url) return false
  return url.startsWith('https://') || url.startsWith('http://')
}

export function ConflictStaleBanner({ item }: { item: PdlcCompoundLearning }) {
  const hasConflicts = item.conflicting_rule_ids.length > 0
  const hasStale = item.stale_paths.length > 0
  if (!hasConflicts && !hasStale) return null
  const tone = hasConflicts ? 'border-destructive/40 bg-destructive/10' : 'border-warning/40 bg-warning/10'
  return (
    <div
      role="alert"
      data-testid={`compound-warning-${item.id}`}
      className={`rounded-lg border p-2.5 text-xs text-foreground space-y-1 ${tone}`}
    >
      {hasConflicts && (
        <p>
          <span className="font-semibold">Conflicting rules:</span>{' '}
          <span className="font-mono">{item.conflicting_rule_ids.join(', ')}</span>
        </p>
      )}
      {hasStale && (
        <p>
          <span className="font-semibold">Stale paths:</span>{' '}
          <span className="font-mono">{item.stale_paths.join(', ')}</span>
        </p>
      )}
    </div>
  )
}

export function CompoundDiffPreview({ itemId, patchDiff }: { itemId: string; patchDiff: string }) {
  const [open, setOpen] = useState(true)
  const [copied, setCopied] = useState(false)

  const handleCopy = async () => {
    try {
      await navigator.clipboard?.writeText(patchDiff)
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    } catch {
      setCopied(false)
    }
  }

  return (
    <div data-testid={`compound-diff-section-${itemId}`} className="space-y-2">
      <div className="flex flex-wrap items-center gap-2">
        <Button type="button" variant="outline" size="sm" aria-expanded={open} onClick={() => setOpen((v) => !v)}>
          {open ? 'Hide diff' : 'Diff Preview'}
        </Button>
        <Button type="button" variant="outline" size="sm" onClick={() => void handleCopy()}>
          {copied ? 'Copied' : 'Copy Diff'}
        </Button>
      </div>
      {open && (
        <pre
          data-testid={`compound-diff-preview-${itemId}`}
          className="overflow-x-auto rounded-lg border border-border bg-background/60 p-3 font-mono text-[11px] text-foreground whitespace-pre"
        >
          {patchDiff}
        </pre>
      )}
    </div>
  )
}

export function DrillPreviewSection({
  item,
  onLoadDrill,
}: {
  item: PdlcCompoundLearning
  onLoadDrill: (learningId: string) => Promise<PdlcAcademyDrill>
}) {
  const [open, setOpen] = useState(false)
  const [loading, setLoading] = useState(false)
  const [drill, setDrill] = useState<PdlcAcademyDrill | null>(item.academy_drill)
  const [error, setError] = useState<string | null>(null)

  const handleToggle = async () => {
    if (open) return setOpen(false)
    setOpen(true)
    if (drill) return
    setLoading(true)
    setError(null)
    try {
      setDrill(await onLoadDrill(item.id))
    } catch {
      setError('Could not load academy_drill@1 preview.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="space-y-2">
      <Button
        type="button"
        variant="outline"
        size="sm"
        aria-expanded={open}
        data-testid={`compound-drill-toggle-${item.id}`}
        onClick={() => void handleToggle()}
      >
        {open ? 'Hide academy drill' : 'Preview academy drill'}
      </Button>
      {open && (
        <div
          data-testid={`compound-drill-preview-${item.id}`}
          className="rounded-lg border border-border bg-background/60 p-3.5 text-xs space-y-2.5"
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-mono font-semibold text-foreground">{drill?.schema_version || 'academy_drill@1'}</span>
              <span className="text-[11px] text-muted-foreground">Read-only drill preview</span>
            </div>
            {drill && (
              <StatusBadge size="sm" status="neutral">{`${drill.drill_id} · ${drill.difficulty}`}</StatusBadge>
            )}
          </div>
          {loading && <p className="text-muted-foreground">Loading drill preview…</p>}
          {error && <p role="alert" className="text-destructive">{error}</p>}
          {!loading && !error && drill && (
            <dl className="space-y-2.5 text-xs">
              <div className="space-y-0.5"><dt className="font-medium text-muted-foreground">Scenario</dt><dd className="text-foreground">{drill.prompt_scenario}</dd></div>
              <div className="space-y-0.5"><dt className="font-medium text-muted-foreground">Expected decision</dt><dd className="text-foreground">{drill.expected_decision}</dd></div>
              <div className="space-y-0.5"><dt className="font-medium text-muted-foreground">Misconception tested</dt><dd className="text-foreground">{drill.misconception_tested}</dd></div>
              <div className="space-y-1">
                <dt className="font-medium text-muted-foreground">Regression test</dt>
                <dd>
                  <span className="inline-block rounded border border-border bg-muted/40 px-2 py-0.5 font-mono text-[11px] text-foreground">
                    {drill.regression_test_path}
                  </span>
                </dd>
              </div>
            </dl>
          )}
        </div>
      )}
    </div>
  )
}
