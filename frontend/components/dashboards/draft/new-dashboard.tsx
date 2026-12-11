'use client'

/**
 * PRD-300 §5.13 (US-211, US-213) — a manager's part of the Dashboards page: describing a dashboard to Auto, in place
 * (the design's way A).
 *
 * - At rest: "What do you want to see?" with its example, Build (Enter sends too) and, under it, the connected apps
 *   by name; then, on a first visit, the starting points where the list would be, and the list (`rest`).
 * - Building: the box holds the sentence and Stop; one status line says what Auto is doing; under it the placeholder
 *   tiles. No count of tiles.
 * - The draft: the band (Discard, Save this dashboard), the slim box that continues the same chat, the note with
 *   Auto's closing words, the draft's title and its tiles with the figures the browser read. Auto never sees them.
 * - No draft: the note, its action, and the line that no draft was made.
 *
 * The draft is held in Data's store, so it survives moving between the app's pages; closing or reloading the tab
 * while one is held asks first (the browser's own question).
 */
import { useState, type ReactNode } from 'react'

import { DashboardSurface } from '@/components/dashboards/tiles/dashboard-surface'
import { DraftingTiles } from '@/components/dashboards/tiles/drafting-tiles'
import { INERT_TILE, type TileContextValue } from '@/components/dashboards/tiles/tile-context'
import { useUnloadGuard } from '@/components/shared/page/draft/leave-listeners'
import { useDashboards } from '@/hooks/use-dashboards'
import { BUILD, CHANGE_EXAMPLE, DESCRIBE_EXAMPLE, SAVE_DASHBOARD, SEND, WHAT_SHOULD_CHANGE, WHAT_TO_SEE } from '@/lib/dashboards/labels'
import type { Starter } from '@/lib/dashboards/types'

import { DescribeBox } from './describe-box'
import { AutoNote, ConnectedLine, DraftBand, Said, WorkingLine } from './draft-parts'
import { HeldElsewhere } from './held-elsewhere'
import { Starters } from './starters'
import { useDraftFigures } from './use-draft-figures'
import { useNewDashboard, type NewDashboardState } from './use-new-dashboard'

/** A draft's tiles: a manager's (a failed tile offers Open Tools, an unconnected one Connect), with no menu. */
export const DRAFT_TILE: TileContextValue = Object.freeze({ ...INERT_TILE, canManage: true })

function TurnSaid({ flow }: { flow: NewDashboardState }) {
  return (
    <>
      {flow.failure !== null && <Said alert>{flow.failure}</Said>}
      {flow.note !== null && <AutoNote words={flow.note.words} after={flow.note.after} />}
    </>
  )
}

function DraftShown({ flow }: { flow: NewDashboardState }) {
  const held = flow.held
  const figures = useDraftFigures(held?.draft.document ?? null)
  const [change, setChange] = useState('')
  useUnloadGuard(true)
  if (held === null) return null
  const answer = figures.answer
  const send = (sentence: string) =>
    void flow.describe(sentence).then((kind) => {
      if (kind === 'drafted') setChange('')
    })
  return (
    <div className="flex flex-col gap-4" data-testid="new-draft">
      <DraftBand
        save={figures.refused === null ? SAVE_DASHBOARD : null}
        saving={flow.saving || answer === null || flow.turn.running}
        onDiscard={flow.discard}
        onSave={() => {
          if (answer !== null) void flow.save(answer)
        }}
      />
      {flow.saveRefused !== null && <Said alert>{flow.saveRefused}</Said>}
      <DescribeBox slim label={WHAT_SHOULD_CHANGE} placeholder={CHANGE_EXAMPLE} action={SEND} running={flow.turn.running} sentence={change} onSentence={setChange} onSend={send} onStop={flow.turn.stop} />
      {flow.turn.running && <WorkingLine doing={flow.turn.doing} />}
      <TurnSaid flow={flow} />
      <h2 className="pt-1.5 font-serif text-2xl font-medium tracking-[-0.01em]">{held.draft.title}</h2>
      {figures.refused !== null ? (
        <Said alert>{figures.refused}</Said>
      ) : answer === null ? (
        <DraftingTiles />
      ) : (
        <DashboardSurface messages={answer.messages} tile={DRAFT_TILE} />
      )}
    </div>
  )
}

export function NewDashboard({ rest }: { rest: ReactNode }) {
  const flow = useNewDashboard()
  const [sentence, setSentence] = useState('')
  const list = useDashboards()
  if (flow.held !== null) return <DraftShown flow={flow} />
  const running = flow.turn.running
  const firstVisit = list.data !== undefined && list.data.length === 0
  const send = (text: string) =>
    void flow.describe(text).then((kind) => {
      if (kind === 'stopped' || kind === 'drafted') setSentence('')
    })
  const start = (starter: Starter) => {
    if (starter.document === null) setSentence(starter.described_as)
    flow.startFrom(starter)
  }
  return (
    <div className="flex flex-col gap-4" data-testid="new-dashboard">
      <HeldElsewhere here={null} />
      <DescribeBox
        label={WHAT_TO_SEE}
        placeholder={DESCRIBE_EXAMPLE}
        action={BUILD}
        running={running}
        sentence={sentence}
        onSentence={setSentence}
        onSend={send}
        onStop={flow.turn.stop}
        foot={running ? <WorkingLine doing={flow.turn.doing} /> : <ConnectedLine />}
      />
      <TurnSaid flow={flow} />
      {running ? (
        <DraftingTiles />
      ) : (
        <>
          {firstVisit && <Starters busy={running} onStart={start} />}
          {rest}
        </>
      )}
    </div>
  )
}
