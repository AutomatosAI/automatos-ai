'use client'

/**
 * PRD-300, the page at rest (owner's decision of 12 Dec 2026) — a manager's first visit, before any dashboard is
 * saved: the first starting point that comes with a document (`GET /api/dashboards/starters`; with nothing connected,
 * only those that need no app) drawn full width with today's figures, as a dashboard is, and one slim line above it:
 * "This is a starting point.", Save it, Edit it, and "Describe a new dashboard". Not the draft band, and no Tell Auto
 * bar: nothing is held until Edit it.
 *
 * - Save it makes the dashboard from it as drawn (the checked document the figures were read for), not marked as made
 *   by Auto, and opens it.
 * - Edit it opens it as a draft (the Tell Auto bar, the band with Discard and Save this dashboard).
 * - "Describe a new dashboard" goes to the new dashboard's page, where the sentence goes to Auto.
 *
 * With no starting point that comes with a document, the starting points are offered as cards (./starters.tsx).
 */
import Link from 'next/link'

import { Button } from '@/components/ui/button'
import { DashboardSurface } from '@/components/dashboards/tiles/dashboard-surface'
import { DraftingTiles } from '@/components/dashboards/tiles/drafting-tiles'
import { INERT_TILE, type TileContextValue } from '@/components/dashboards/tiles/tile-context'
import { ErrorState, LoadingState } from '@/components/shared'
import { useDashboardStarters } from '@/hooks/use-dashboards'
import { CONNECT_AN_APP, LOADING_DASHBOARDS, STARTERS_FAILED_TITLE } from '@/lib/dashboards/labels'
import { DESCRIBE_A_NEW_DASHBOARD, EDIT_IT, SAVE_IT, STARTING_POINT } from '@/lib/dashboards/labels-at-rest'
import type { Starter } from '@/lib/dashboards/types'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { BAR_BUTTON } from '../open/bar-button'
import { NEW_DASHBOARD_HREF } from '../page/hrefs'
import { OpenToolsLink, Said } from './draft-parts'
import { Starters, startersToOffer } from './starters'
import { useConnectedApps } from './use-connected-apps'
import { useDraftFigures } from './use-draft-figures'
import type { NewDashboardState } from './use-new-dashboard'

/** A draft's tiles, and a starting point's: a manager's (a failed tile offers Open Tools, an unconnected one Connect), with no menu. */
export const DRAFT_TILE: TileContextValue = Object.freeze({ ...INERT_TILE, canManage: true })

const LINK = 'text-[12.5px] text-muted-foreground underline-offset-4 hover:text-foreground hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring'

/** The first starting point offered that comes with a document, or undefined. */
function firstDrawable(starters: readonly Starter[], nothingConnected: boolean): Starter | undefined {
  return startersToOffer(starters, nothingConnected).find((starter) => starter.ready && starter.document !== null)
}

interface DrawnProps {
  readonly starter: Starter
  readonly flow: NewDashboardState
  readonly nothingConnected: boolean
}

function StartingPointLine({ starter, flow, canSave, onSave }: { starter: Starter; flow: NewDashboardState; canSave: boolean; onSave: () => void }) {
  return (
    <div role="region" aria-label={STARTING_POINT} className="flex flex-wrap items-center gap-x-3 gap-y-2 text-[13px]" data-testid="starting-point-line">
      <span className="text-foreground">{STARTING_POINT}</span>
      <Button type="button" size="sm" className={BAR_BUTTON} disabled={!canSave || flow.saving} onClick={onSave}>
        {SAVE_IT}
      </Button>
      <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} onClick={() => flow.startFrom(starter)}>
        {EDIT_IT}
      </Button>
      <Link href={NEW_DASHBOARD_HREF} className={LINK}>
        {DESCRIBE_A_NEW_DASHBOARD}
      </Link>
    </div>
  )
}

function Drawn({ starter, flow, nothingConnected }: DrawnProps) {
  const figures = useDraftFigures(starter.document)
  const answer = figures.answer
  return (
    <div className="flex flex-col gap-3" data-testid="starting-point">
      <StartingPointLine starter={starter} flow={flow} canSave={answer !== null && figures.refused === null}
        onSave={() => {
          if (answer !== null) void flow.saveStarter(starter, answer)
        }} />
      {flow.saveRefused !== null && <Said alert>{flow.saveRefused}</Said>}
      {nothingConnected && (
        <div className="flex flex-wrap items-center gap-3" data-testid="connect-an-app">
          <p className="text-[13px] text-foreground">{CONNECT_AN_APP}.</p>
          <OpenToolsLink />
        </div>
      )}
      <h2 className="font-serif text-2xl font-medium tracking-[-0.01em]">{starter.title}</h2>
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

export function StartingPoint({ flow }: { flow: NewDashboardState }) {
  const starters = useDashboardStarters()
  const apps = useConnectedApps()
  if (starters.isLoading) return <LoadingState variant="cards" label={LOADING_DASHBOARDS} />
  if (starters.isError) {
    return <ErrorState title={STARTERS_FAILED_TITLE} description={themeErrorMessage(starters.error)} onRetry={() => void starters.refetch()} />
  }
  const nothingConnected = apps.data !== undefined && apps.data.length === 0
  const first = firstDrawable(starters.data ?? [], nothingConnected)
  if (first === undefined) return <Starters busy={false} onStart={flow.startFrom} />
  return <Drawn starter={first} flow={flow} nothingConnected={nothingConnected} />
}
