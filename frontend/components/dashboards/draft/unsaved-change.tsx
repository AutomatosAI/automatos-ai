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
 * Nothing it draws is sent to Auto.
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
import type { DraftAnswer, PageMessage } from '@/lib/dashboards/types'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { DraftBand, Said } from './draft-parts'
import { changedIdsOf, versionSentence } from './outcomes'
import { useDraftFigures } from './use-draft-figures'

export interface UnsavedChangeViewProps {
  readonly dashboardId: string
  /** The shown version's document, to mark what differs; null while none is shown. */
  readonly shown: PageMessage | null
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
}

function SaveRow({ answer, needsApproval, saving, onCancel, onSave }: {
  answer: DraftAnswer
  needsApproval: boolean
  saving: boolean
  onCancel: () => void
  onSave: (answer: DraftAnswer, note: string) => void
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
        <Button type="button" size="sm" className={BAR_BUTTON} disabled={saving} onClick={() => onSave(answer, note.trim())}>
          {SAVE_VERSION}
        </Button>
      </div>
    </div>
  )
}

function useSaveVersion(dashboardId: string, onSaved: (sentence: string) => void) {
  const save = useSaveDashboardVersion(dashboardId)
  const [refused, setRefused] = useState<string | null>(null)
  const run = async (answer: DraftAnswer, note: string) => {
    setRefused(null)
    try {
      const change = await save.mutateAsync({ document: answer.document, ...(note === '' ? {} : { note }) })
      onSaved(versionSentence(change))
    } catch (error) {
      setRefused(themeErrorMessage(error))
    }
  }
  return { run, refused, saving: save.isLoading }
}

export function UnsavedChangeView(props: UnsavedChangeViewProps) {
  const { dashboardId, shown, document, needsApproval, tile, onDiscard, onSaved, children } = props
  const figures = useDraftFigures(document, dashboardId)
  const [asking, setAsking] = useState(false)
  const saving = useSaveVersion(dashboardId, onSaved)
  const changedIds = useMemo(() => changedIdsOf(shown, document), [shown, document])
  const marked = useMemo<TileContextValue>(() => ({ ...tile, changedIds }), [tile, changedIds])
  const answer = figures.answer
  return (
    <div className="flex flex-col gap-4" data-testid="unsaved-change">
      <DraftBand
        save={figures.refused === null ? SAVE_VERSION : null}
        saving={answer === null || saving.saving}
        onDiscard={onDiscard}
        onSave={() => setAsking(true)}
      />
      {asking && answer !== null && (
        <SaveRow answer={answer} needsApproval={needsApproval} saving={saving.saving} onCancel={() => setAsking(false)} onSave={(a, note) => void saving.run(a, note)} />
      )}
      {saving.refused !== null && <Said alert>{saving.refused}</Said>}
      {children}
      {figures.refused !== null ? (
        <Said alert>{figures.refused}</Said>
      ) : answer === null ? (
        <DraftingTiles />
      ) : (
        <DashboardSurface messages={answer.messages} tile={marked} />
      )}
    </div>
  )
}
