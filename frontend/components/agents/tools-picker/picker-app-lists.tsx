'use client'

/**
 * PRD-315 6.4 — the apps of the agent Tools tab. First the ones this agent has: ticked at the last save, or its own
 * and not connected, or connected here just now. Every other connected app is in one card, closed until it is
 * opened, that says how many it holds. Both show their first rows, then "Show more".
 *
 * An app's place comes from what was last saved, not from its tick box, so a row does not jump when it is ticked.
 * While the person searches, the card opens on the apps that match, so an app that is already connected is found
 * too; the catalogue's matches (apps to connect) are above, as before.
 */
import type { ReactNode } from 'react'

import { SettingsCard } from '@/components/shared/fold/settings-card'
import { ShowMore, useFirstRows } from '@/components/shared/fold/show-more'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { TileGrid } from '@/components/shared/page/columns'
import type { TileSize } from '@/components/shared/page/columns'
import type { AppAccessMode } from '../page/draft/settings-draft-model'
import type { PickerApp } from './agent-tool'
import { EVERY_APP_STATUS, NO_APP_TICKED, OTHER_APPS_TITLE, onOf, otherAppsSummary } from './picker-copy'
import { MIN_SEARCH_LENGTH } from './use-picker-search'

/** What the agent has, as last saved, and whether the card with the rest is open. */
export interface PickerFold {
  readonly savedIds: readonly number[]
  readonly opening: CardOpening
}

export interface PickerAppListsProps {
  /** Every app the tab lists with a tick box: connected ones first, then this agent's that are not. */
  readonly apps: readonly PickerApp[]
  readonly selectedIds: readonly number[]
  readonly fold: PickerFold
  /** This agent's app, whatever was saved: not connected, or connected here just now. */
  readonly isOwn: (app: PickerApp) => boolean
  /** The search text as typed. */
  readonly search: string
  readonly tile: TileSize
  readonly drawRow: (app: PickerApp) => ReactNode
  /** PRD-318 US-302.4 (D1): 'all' means every connected app is active without ticking rows. */
  readonly appAccessMode?: AppAccessMode
  /** Number of connected workspace apps (used for the count line when appAccessMode === 'all'). */
  readonly connectedCount?: number
}

/** How many apps each part shows first, and how many "Show more" adds: whole rows of two, three or four tiles. */
const FIRST_APPS = 12
const FIRST_OTHER_APPS = 24

/** Whether an app's name holds the searched text; never while the text is too short to search for. */
function matcherOf(search: string): (app: PickerApp) => boolean {
  const needle = search.trim().toLowerCase()
  return (app) => needle.length >= MIN_SEARCH_LENGTH && app.displayName.toLowerCase().includes(needle)
}

export function PickerAppLists({
  apps, selectedIds, fold, isOwn, search, tile, drawRow, appAccessMode, connectedCount,
}: PickerAppListsProps) {
  const hasIt = (app: PickerApp) => isOwn(app) || fold.savedIds.includes(app.id)
  const matches = matcherOf(search)
  const has = useFirstRows(apps.filter(hasIt), FIRST_APPS)
  const others = apps.filter((app) => !hasIt(app))
  const found = others.filter(matches)
  const searching = found.length > 0
  const otherRows = useFirstRows(searching ? found : others, FIRST_OTHER_APPS)
  const waiting = others.filter((app) => selectedIds.includes(app.id)).length
  const ticked = apps.filter((app) => selectedIds.includes(app.id)).length
  // A match past the first rows is shown too, so a search never misses an app the agent has.
  const hasShown = [...has.shown, ...apps.filter((app) => hasIt(app) && matches(app) && !has.shown.includes(app))]
  const line = otherAppsSummary(others.length - waiting, waiting)
  const everyApp = appAccessMode === 'all'
  const countText = onOf(everyApp ? (connectedCount ?? apps.length) : ticked, apps.length)
  return (
    <div className="space-y-3">
      <p role="status" className="text-xs text-muted-foreground" data-testid="picker-count">{countText}</p>
      {everyApp && (
        <p className="text-sm text-muted-foreground" data-testid="picker-every-app">{EVERY_APP_STATUS}</p>
      )}
      {has.total === 0
        ? (!everyApp && <p className="text-sm text-muted-foreground" data-testid="picker-none-ticked">{NO_APP_TICKED}</p>)
        : (
          <div>
            <TileGrid tile={tile}>{hasShown.map(drawRow)}</TileGrid>
            <ShowMore list={{ ...has, shown: hasShown }} />
          </div>
        )}
      {others.length > 0 && (
        <SettingsCard
          title={OTHER_APPS_TITLE} description={line} summary={line} unsaved={waiting > 0} testId="picker-other-apps"
          open={searching || fold.opening.open} onOpenChange={fold.opening.onOpenChange}
        >
          <div>
            <TileGrid tile={tile} testId="picker-others-grid">{otherRows.shown.map(drawRow)}</TileGrid>
            <ShowMore list={otherRows} />
          </div>
        </SettingsCard>
      )}
    </div>
  )
}
