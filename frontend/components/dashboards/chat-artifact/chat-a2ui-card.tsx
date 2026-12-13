'use client'

/**
 * EXP-022 (IDEA-030) — Inline A2UI 1.0 artifact card inside a chat turn:
 *   - Evaluates the A2UI 1.0 document live via `POST /api/dashboards/draft` (real feeds + a2ui-core check).
 *   - Renders directly with PRD-300's `<DashboardSurface>` (Studio Look styled, zero LLM at render time).
 *   - Lets the user flip chart kind (`bar` / `line` / `area` / `parts`) inline.
 *   - Offers 1-click "Add to a dashboard" (create new via `POST /api/dashboards` OR append to an existing
 *     dashboard via `GET /api/dashboards/{id}` + `PUT /api/dashboards/{id}/version`).
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import Link from 'next/link'
import { Check, ExternalLink, LayoutDashboard, Plus, RefreshCw } from 'lucide-react'

import { DashboardSurface } from '@/components/dashboards/tiles/dashboard-surface'
import type { TileContextValue } from '@/components/dashboards/tiles/tile-context'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { apiClient } from '@/lib/api-client'
import {
  mergeArtifactIntoDashboard,
  switchChartKind,
  type ChartKind,
} from '@/lib/dashboards/chat-artifact-helpers'
import type { DashboardListItem, PageMessage } from '@/lib/dashboards/types'
import { cn } from '@/lib/utils'

const CHART_KINDS: readonly { readonly kind: ChartKind; readonly label: string }[] = [
  { kind: 'bar', label: 'Bar' },
  { kind: 'line', label: 'Line' },
  { kind: 'area', label: 'Area' },
  { kind: 'parts', label: 'Pie' },
]

const NOTHING_CHANGED: ReadonlySet<string> = new Set()

export interface ChatA2uiCardProps {
  readonly title: string
  readonly describedAs: string
  readonly document: PageMessage
  readonly onDocumentChange?: (next: PageMessage) => void
}

function hasChart(doc: PageMessage): boolean {
  return doc.createSurface.components.some((c) => c.component === 'Chart')
}

function firstChartKind(doc: PageMessage): ChartKind {
  const chart = doc.createSurface.components.find((c) => c.component === 'Chart')
  const k = chart?.kind
  return k === 'line' || k === 'area' || k === 'parts' ? k : 'bar'
}

export function ChatA2uiCard({ title, describedAs, document: initialDoc, onDocumentChange }: ChatA2uiCardProps) {
  const [doc, setDoc] = useState<PageMessage>(initialDoc)
  const [evaluated, setEvaluated] = useState<PageMessage | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  const [showAdd, setShowAdd] = useState(false)
  const [dashboards, setDashboards] = useState<readonly DashboardListItem[]>([])
  const [targetId, setTargetId] = useState<string>('__new__')
  const [newTitle, setNewTitle] = useState(title)
  const [saving, setSaving] = useState(false)
  const [savedLink, setSavedLink] = useState<{ id: string; title: string; action: 'created' | 'appended' } | null>(null)

  useEffect(() => {
    setDoc(initialDoc)
  }, [initialDoc])

  const evaluateLive = useCallback(async (candidate: PageMessage) => {
    setLoading(true)
    setError(null)
    try {
      const answer = await apiClient.draftDashboard(candidate)
      setEvaluated(answer.messages[0] ?? candidate)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not evaluate live feeds')
      setEvaluated(candidate)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void evaluateLive(doc)
  }, [doc, evaluateLive])

  const handleKindChange = (kind: ChartKind) => {
    const next = switchChartKind(doc, kind)
    setDoc(next)
    onDocumentChange?.(next)
    if (evaluated) {
      setEvaluated(switchChartKind(evaluated, kind))
    }
  }

  const openAddPanel = async () => {
    setShowAdd((open) => !open)
    try {
      const list = await apiClient.listDashboards()
      setDashboards(list)
    } catch {
      setDashboards([])
    }
  }

  const handleSaveToDashboard = async () => {
    setSaving(true)
    setError(null)
    try {
      if (targetId === '__new__') {
        const res = await apiClient.makeDashboard({
          title: newTitle.trim() || title,
          document: doc,
          described_as: describedAs,
          made_by_auto: true,
          note: 'Promoted from inline chat A2UI artifact',
        })
        setSavedLink({ id: res.dashboard.id, title: res.dashboard.title, action: 'created' })
      } else {
        const current = await apiClient.getDashboard(targetId)
        const base = current.messages[0]
        if (!base) throw new Error('Selected dashboard has no active version yet')
        const merged = mergeArtifactIntoDashboard(base, doc, `c${Date.now() % 997}`)
        const res = await apiClient.saveDashboardVersion(targetId, merged, `Added "${title}" from chat`)
        setSavedLink({ id: res.dashboard.id, title: res.dashboard.title, action: 'appended' })
      }
      setShowAdd(false)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not save to dashboard')
    } finally {
      setSaving(false)
    }
  }

  const tile = useMemo<TileContextValue>(
    () => ({
      canManage: true,
      refreshing: loading,
      changedIds: NOTHING_CHANGED,
      selectedId: null,
    }),
    [loading],
  )

  const currentKind = firstChartKind(doc)

  return (
    <div className="rounded-xl border border-border bg-card shadow-sm" data-testid="chat-a2ui-card">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border px-4 py-2.5">
        <div className="flex min-w-0 items-center gap-2">
          <LayoutDashboard className="h-4 w-4 flex-none text-primary" />
          <span className="truncate text-sm font-semibold text-foreground">{title}</span>
          <span className="rounded bg-muted px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground">
            A2UI 1.0
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {hasChart(doc) && (
            <div className="flex items-center rounded-md border border-border bg-background p-0.5">
              {CHART_KINDS.map(({ kind, label }) => (
                <button
                  key={kind}
                  type="button"
                  onClick={() => handleKindChange(kind)}
                  className={cn(
                    'rounded px-2 py-0.5 text-[11px] font-medium transition-colors',
                    currentKind === kind
                      ? 'bg-primary text-primary-foreground'
                      : 'text-muted-foreground hover:text-foreground',
                  )}
                >
                  {label}
                </button>
              ))}
            </div>
          )}
          <Button
            type="button"
            variant="ghost"
            size="sm"
            className="h-7 px-2 text-xs"
            onClick={() => void evaluateLive(doc)}
            disabled={loading}
          >
            <RefreshCw className={cn('h-3.5 w-3.5', loading && 'animate-spin')} />
          </Button>
          <Button type="button" size="sm" className="h-7 gap-1 px-2.5 text-xs" onClick={() => void openAddPanel()}>
            <Plus className="h-3.5 w-3.5" />
            Add to a dashboard
          </Button>
        </div>
      </div>

      {showAdd && (
        <div className="border-b border-border bg-muted/30 px-4 py-3 text-xs">
          <p className="mb-2 font-medium text-foreground">Promote this chat artifact to a live dashboard</p>
          <div className="flex flex-wrap items-center gap-2">
            <select
              value={targetId}
              onChange={(e) => setTargetId(e.target.value)}
              className="h-8 rounded-md border border-border bg-background px-2 text-xs text-foreground"
            >
              <option value="__new__">+ Create new dashboard</option>
              {dashboards.map((d) => (
                <option key={d.id} value={d.id}>
                  Append to: {d.title}
                </option>
              ))}
            </select>
            {targetId === '__new__' && (
              <Input
                value={newTitle}
                onChange={(e) => setNewTitle(e.target.value)}
                placeholder="Dashboard title"
                className="h-8 max-w-xs text-xs"
              />
            )}
            <Button type="button" size="sm" className="h-8 text-xs" onClick={() => void handleSaveToDashboard()} disabled={saving}>
              {saving ? 'Saving…' : targetId === '__new__' ? 'Create dashboard' : 'Append tiles'}
            </Button>
            <Button type="button" variant="ghost" size="sm" className="h-8 text-xs" onClick={() => setShowAdd(false)}>
              Cancel
            </Button>
          </div>
        </div>
      )}

      {savedLink && (
        <div className="flex items-center justify-between gap-2 border-b border-border bg-emerald-500/10 px-4 py-2 text-xs text-foreground">
          <span className="flex items-center gap-1.5 font-medium">
            <Check className="h-3.5 w-3.5 text-emerald-500" />
            {savedLink.action === 'created' ? 'Created dashboard' : 'Appended tiles to'} “{savedLink.title}”
          </span>
          <Link
            href={`/dashboards/${savedLink.id}`}
            className="inline-flex items-center gap-1 font-medium text-primary hover:underline"
          >
            Open dashboard
            <ExternalLink className="h-3 w-3" />
          </Link>
        </div>
      )}

      {error && (
        <div className="border-b border-border bg-destructive/10 px-4 py-2 text-xs text-destructive">
          {error}
        </div>
      )}

      <div className="p-4">
        {evaluated ? (
          <DashboardSurface messages={[evaluated]} tile={tile} />
        ) : (
          <p className="text-xs text-muted-foreground">Evaluating live A2UI surface…</p>
        )}
      </div>
    </div>
  )
}
