'use client'

/**
 * PRD-300 §5.13 (US-211, US-213) and the "Tell Auto" bar (11 Dec) — a manager's part of the Dashboards page:
 * describing a dashboard to Auto, in place.
 *
 * - At rest: "What do you want to see?" with its example, Build (Enter sends too) and, under it, the connected apps
 *   by name (the box is the bar's field, so a sentence put back after Undo of a first draft or a dismissed answer is
 *   there); then, on a first visit, the starting points where the list would be, and the list (`rest`).
 * - Once a sentence is sent, the new dashboard being described: its title ("Untitled dashboard" until a draft comes),
 *   the placeholder tiles while Auto drafts (the whole surface shimmers), then the draft's tiles with the figures the
 *   browser read (Auto never sees them), and the bar pinned to the bottom with Auto's answer, Earlier, the example
 *   chips (from the connected apps, then from the draft) and the band (Discard, which asks first, and Save this
 *   dashboard) docked above it once a draft is kept. With no draft, the card says so; dismissing it returns to rest.
 *
 * The draft is held in Data's store, so it survives moving between the app's pages; closing or reloading the tab
 * while one is held asks first (the browser's own question).
 */
import { useMemo, type ReactNode } from 'react'

import { DashboardSurface } from '@/components/dashboards/tiles/dashboard-surface'
import { DraftingTiles } from '@/components/dashboards/tiles/drafting-tiles'
import { INERT_TILE, type TileContextValue } from '@/components/dashboards/tiles/tile-context'
import { useUnloadGuard } from '@/components/shared/page/draft/leave-listeners'
import { useDashboards } from '@/hooks/use-dashboards'
import {
  BUILD,
  DESCRIBE_EXAMPLE,
  DRAFT_BAND,
  SAVE_DASHBOARD,
  WHAT_TO_SEE,
  YOU_SEE_FIGURES,
} from '@/lib/dashboards/labels'
import {
  DESCRIBE_THIS,
  DESCRIBE_THIS_LINE,
  DISCARD_DRAFT_LINE,
  DISCARD_DRAFT_TITLE,
  NO_TILES_YET,
  UNTITLED_DASHBOARD,
} from '@/lib/dashboards/labels-tell-auto'
import type { Starter } from '@/lib/dashboards/types'

import { barView, drawnMessages, type BarView } from './bar-view'
import { DescribeBox } from './describe-box'
import { DockBand } from './dock-band'
import { ConnectedLine, Said } from './draft-parts'
import { exampleChips } from './example-chips'
import { tileLabelOf } from './exchanges'
import { HeldElsewhere } from './held-elsewhere'
import { Starters } from './starters'
import { TellAutoDock } from './tell-auto-dock'
import { useAttached } from './use-attached'
import { useConnectedSources } from './use-connected-apps'
import { useDraftFigures, type DraftFigures } from './use-draft-figures'
import { useNewDashboard, type NewDashboardState } from './use-new-dashboard'
import { WorkingSurface } from './working-surface'

/** A draft's tiles: a manager's (a failed tile offers Open Tools, an unconnected one Connect), with no menu. */
export const DRAFT_TILE: TileContextValue = Object.freeze({ ...INERT_TILE, canManage: true })

function DraftTiles({ flow, figures, view }: { flow: NewDashboardState; figures: DraftFigures; view: BarView }) {
  const tile = useMemo<TileContextValue>(() => ({ ...DRAFT_TILE, marks: view.marks }), [view.marks])
  if (flow.held === null) {
    if (flow.sentences.turn.running) return <DraftingTiles />
    return (
      <div className="flex flex-col gap-1.5 rounded-xl border border-dashed border-border p-7" data-testid="describe-this">
        <p className="font-serif text-[19px] font-medium">{DESCRIBE_THIS}</p>
        <p className="text-[13px] text-muted-foreground">{DESCRIBE_THIS_LINE}</p>
      </div>
    )
  }
  if (figures.refused !== null) return <Said alert>{figures.refused}</Said>
  if (figures.answer === null) return <DraftingTiles />
  return <DashboardSurface messages={drawnMessages(figures.answer.messages, flow.sentences.open, view.openDiff.leaving, null)} tile={tile} />
}

/** The band shows once a draft is kept (or held from a starting point or an earlier visit), not under a first draft still open. */
function bandShown({ held, sentences }: NewDashboardState): boolean {
  if (held === null || sentences.open !== null) return false
  return !sentences.turn.running || sentences.exchanges.some((exchange) => exchange.fate === 'kept')
}

function Band({ flow, figures }: { flow: NewDashboardState; figures: DraftFigures }) {
  if (!bandShown(flow)) return null
  const answer = figures.answer
  return (
    <DockBand
      words={DRAFT_BAND}
      line={YOU_SEE_FIGURES}
      save={figures.refused === null ? SAVE_DASHBOARD : null}
      saving={flow.saving || answer === null || flow.sentences.turn.running}
      discardTitle={DISCARD_DRAFT_TITLE}
      discardLine={DISCARD_DRAFT_LINE}
      onDiscard={flow.discard}
      onSave={() => {
        if (answer !== null) void flow.save(answer)
      }}
    />
  )
}

function Describing({ flow }: { flow: NewDashboardState }) {
  const held = flow.held
  const document = held?.draft.document ?? null
  const figures = useDraftFigures(document)
  const attached = useAttached()
  const apps = useConnectedSources().data ?? []
  useUnloadGuard(held !== null)
  const { open, card } = flow.sentences
  const view = useMemo(() => barView({ shown: null, held: document, open, card }), [document, open, card])
  return (
    <div className="flex flex-col gap-4" data-testid="new-draft">
      <div className="flex flex-col gap-0.5 pt-1.5">
        <h2 className="font-serif text-2xl font-medium tracking-[-0.01em]">{held?.draft.title ?? UNTITLED_DASHBOARD}</h2>
        {held === null && <p className="text-[13px] text-muted-foreground">{NO_TILES_YET}</p>}
      </div>
      {flow.saveRefused !== null && <Said alert>{flow.saveRefused}</Said>}
      <WorkingSurface changing={view.wholeChanging && held !== null}>
        <DraftTiles flow={flow} figures={figures} view={view} />
      </WorkingSurface>
      <TellAutoDock
        sentences={flow.sentences}
        attached={attached}
        labelOf={(id) => tileLabelOf(document, id)}
        chips={exampleChips(document, [], apps)}
        legend={view.legend}
        canAttach={false}
        onSend={flow.describe}
        above={<Band flow={flow} figures={figures} />}
      />
    </div>
  )
}

function AtRest({ flow, rest }: { flow: NewDashboardState; rest: ReactNode }) {
  // The box shares the bar's field: a sentence Undo, Stop or a dismissed answer puts back is here at rest.
  const field = flow.sentences.field
  const list = useDashboards()
  const firstVisit = list.data !== undefined && list.data.length === 0
  return (
    <div className="flex flex-col gap-4" data-testid="new-dashboard">
      <HeldElsewhere here={null} />
      <DescribeBox
        label={WHAT_TO_SEE}
        placeholder={DESCRIBE_EXAMPLE}
        action={BUILD}
        sentence={field.text}
        onSentence={field.setText}
        onSend={flow.describe}
        foot={<ConnectedLine />}
        fieldRef={field.ref}
      />
      {firstVisit && <Starters busy={false} onStart={(starter: Starter) => flow.startFrom(starter)} />}
      {rest}
    </div>
  )
}

export function NewDashboard({ rest }: { rest: ReactNode }) {
  const flow = useNewDashboard()
  return flow.describing ? <Describing flow={flow} /> : <AtRest flow={flow} rest={rest} />
}
