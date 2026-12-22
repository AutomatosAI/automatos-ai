'use client'

/**
 * PRD-300 §5.13, §5.14 (US-214; shared with US-215) — a dashboard with a change that is not saved, drawn in place of
 * the shown version: the band ("Draft. Nothing is saved yet.", Discard, "Save this version"), then the tiles of the
 * unsaved document with the figures the browser reads for it (`POST /api/dashboards/draft` with the dashboard's id),
 * each part that differs from the shown version marked "Changed, not saved" (the tile context's `changedIds`).
 *
 * "Save this version" opens the note (optional) and, where the edition asks, the line that another manager must
 * approve it; saving saves the checked document as a version and tells `onSaved` the outcome in the frame's words
 * (shown at once, or waiting). A refusal is the server's sentence, and the change is kept. Discard is the page's.
 *
 * Exported for the editor (Edit), which saves its own changes through this same view: give it the document as edited.
 * A change made by hand reads no new source, so the editor also gives `figures`, the shown version's latest figures:
 * the document is drawn with them and the draft route is not asked (each ask runs every source from a connected app
 * as a trial, which counts towards the workspace's hourly limit). Nothing it draws is sent to Auto.
 */
import { useMemo, useState, type ReactNode } from 'react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { BAR_BUTTON } from '@/components/dashboards/open/bar-button'
import { DashboardSurface } from '@/components/dashboards/tiles/dashboard-surface'
import { DraftingTiles } from '@/components/dashboards/tiles/drafting-tiles'
import type { TileContextValue } from '@/components/dashboards/tiles/tile-context'
import { useSaveDashboardVersion } from '@/hooks/use-dashboard-edit'
import { CANCEL, NEEDS_APPROVAL_NOTICE, NOTE_LABEL, NOTE_MAX_LENGTH, SAVE_VERSION } from '@/lib/dashboards/labels'
import type { DataMessage, PageMessage } from '@/lib/dashboards/types'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { DraftBand, Said } from './draft-parts'
import { changedIdsOf, versionSentence } from './outcomes'
import { useDraftFigures } from './use-draft-figures'

export interface UnsavedChangeViewProps {
  readonly dashboardId: string
  /** The shown version's document, to mark what differs; null while none is shown. */
  readonly shown: PageMessage | null
  /** The shown version the change was made from: saving is refused when someone saved since. */
  readonly baseVersion: string | null
  /** The document as changed, not saved. */
  readonly document: PageMessage
  /** Saving waits for another manager (the read's `needs_approval`). */
  readonly needsApproval: boolean
  /** What the page tells the tiles; the view sets `changedIds`. */
  readonly tile: TileContextValue
  readonly onDiscard: () => void
  /** The version is saved: `sentence` is the outcome to say. */
  readonly onSaved: (sentence: string) => void
  /** Drawn between the band and the tiles. */
  readonly children?: ReactNode
  /** Figures that already answer `document` (its sources are the shown version's): drawn, and the draft route not asked. */
  readonly figures?: DataMessage | null
}

/** The note (optional), the approval line where the edition asks for it, Cancel and Save. Shared with the bar's band. */
export function SaveRow({ document, needsApproval, saving, onCancel, onSave }: {
  document: PageMessage
  needsApproval: boolean
  saving: boolean
  onCancel: () => void
  onSave: (document: PageMessage, note: string) => void
}) {
  const [note, setNote] = useState('')
  return (
    <div className="flex flex-col gap-2 rounded-xl border border-border bg-card px-4 py-3" data-testid="save-version">
      <label className="flex flex-col gap-1.5 text-[12px] font-semibold">
        {NOTE_LABEL}
        <Input value={note} maxLength={NOTE_MAX_LENGTH} onChange={(event) => setNote(event.target.value)} />
      </label>
      {needsApproval && <p className="text-[13px] text-muted-foreground">{NEEDS_APPROVAL_NOTICE}</p>}
      <div className="flex justify-end gap-2">
        <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} onClick={onCancel}>
          {CANCEL}
        </Button>
        <Button type="button" size="sm" className={BAR_BUTTON} disabled={saving} onClick={() => onSave(document, note.trim())}>
          {SAVE_VERSION}
        </Button>
      </div>
    </div>
  )
}

/**
 * Saving a document as a version made from `baseVersion` (the shown version the change started from): the outcome to
 * `onSaved`, a refusal as the server's sentence. Someone saving since refuses it (409), and the change is kept.
 */
export function useSaveVersion(dashboardId: string, onSaved: (sentence: string) => void, baseVersion: string | null) {
  const save = useSaveDashboardVersion(dashboardId)
  const [refused, setRefused] = useState<string | null>(null)
  const run = async (document: PageMessage, note: string) => {
    setRefused(null)
    try {
      const change = await save.mutateAsync({ document, baseVersion, ...(note === '' ? {} : { note }) })
      onSaved(versionSentence(change))
    } catch (error) {
      setRefused(themeErrorMessage(error))
    }
  }
  return { run, refused, saving: save.isLoading }
}

export function UnsavedChangeView(props: UnsavedChangeViewProps) {
  const { dashboardId, shown, baseVersion, document, needsApproval, tile, onDiscard, onSaved, children, figures: known } = props
  const figures = useDraftFigures(known === undefined ? document : null, dashboardId)
  const [asking, setAsking] = useState(false)
  const saving = useSaveVersion(dashboardId, onSaved, baseVersion)
  const changedIds = useMemo(() => changedIdsOf(shown, document), [shown, document])
  const marked = useMemo<TileContextValue>(() => ({ ...tile, changedIds }), [tile, changedIds])
  const answer = figures.answer
  // What is saved: the document the draft route checked, or the document as given when its figures were known.
  const saved = known === undefined ? answer?.document ?? null : document
  return (
    <div className="flex flex-col gap-4" data-testid="unsaved-change">
      <DraftBand
        save={figures.refused === null ? SAVE_VERSION : null}
        saving={saved === null || saving.saving}
        onDiscard={onDiscard}
        onSave={() => setAsking(true)}
      />
      {asking && saved !== null && (
        <SaveRow document={saved} needsApproval={needsApproval} saving={saving.saving} onCancel={() => setAsking(false)} onSave={(doc, note) => void saving.run(doc, note)} />
      )}
      {saving.refused !== null && <Said alert>{saving.refused}</Said>}
      {children}
      {known !== undefined ? (
        <DashboardSurface messages={[document]} data={known} tile={marked} />
      ) : figures.refused !== null ? (
        <Said alert>{figures.refused}</Said>
      ) : answer === null ? (
        <DraftingTiles />
      ) : (
        <DashboardSurface messages={answer.messages} tile={marked} />
      )}
    </div>
  )
}
