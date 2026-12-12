/**
 * PRD-300, the "Tell Auto" bar (A5) — the example chips, built in the browser from the dashboard and never asked of
 * Auto: for an attached tile, the common changes for its kind; with none attached, an idea for each kind of tile the
 * dashboard holds and one for each connected app the dashboard does not read yet; for a new dashboard, ideas from the
 * connected apps. The label says where they come from. Choosing one fills the field without sending. Pure.
 */
import { componentOf, feedsOf, isTile, sourceKindOf } from '@/lib/dashboards/document'
import { DESCRIBE_EXAMPLE } from '@/lib/dashboards/labels'
import {
  IDEAS_FROM_APPS,
  IDEAS_FROM_DASHBOARD,
  KIND_IDEAS,
  TILE_IDEAS,
  ideaFromApp,
  ideasForTile,
  newIdeaFromApp,
} from '@/lib/dashboards/labels-tell-auto'
import type { PageMessage } from '@/lib/dashboards/types'
import { isRecord, isString } from '@/lib/described-pages/guards'

import { tileLabelOf } from './exchanges'

/** A connected app: its key (as a feed's source names it) and its name. */
export interface ConnectedApp {
  readonly app: string
  readonly label: string
}

export interface ExampleChips {
  readonly label: string
  readonly sentences: readonly string[]
}

const MOST_CHIPS = 4
const TOOL_SOURCE = 'tool'

/** The apps the dashboard's tool feeds read, by key. */
export function appsRead(document: PageMessage): ReadonlySet<string> {
  return new Set(
    Object.values(feedsOf(document)).flatMap((feed) => {
      const app = isRecord(feed.source) ? feed.source.app : undefined
      return sourceKindOf(feed) === TOOL_SOURCE && isString(app) ? [app] : []
    }),
  )
}

function forTile(document: PageMessage, id: string): ExampleChips | null {
  const part = componentOf(document, id)
  if (part === undefined || !isTile(part)) return null
  return { label: ideasForTile(tileLabelOf(document, id)), sentences: TILE_IDEAS[part.component] }
}

function forDashboard(document: PageMessage, apps: readonly ConnectedApp[]): ExampleChips {
  const kinds = new Set(document.createSurface.components.filter(isTile).map((part) => part.component))
  const kindIdeas = [...kinds].map((kind) => KIND_IDEAS[kind])
  const read = appsRead(document)
  const appIdeas = apps.filter((app) => !read.has(app.app)).map((app) => ideaFromApp(app.label))
  return { label: IDEAS_FROM_DASHBOARD, sentences: [...appIdeas, ...kindIdeas].slice(0, MOST_CHIPS) }
}

/**
 * The chips for the bar: for the last attached tile on `document`, else for the dashboard, else (no document: a new
 * dashboard) from the connected apps.
 */
export function exampleChips(document: PageMessage | null, attached: readonly string[], apps: readonly ConnectedApp[]): ExampleChips {
  if (document === null) {
    return { label: IDEAS_FROM_APPS, sentences: [DESCRIBE_EXAMPLE, ...apps.map((app) => newIdeaFromApp(app.label))].slice(0, MOST_CHIPS) }
  }
  const last = attached[attached.length - 1]
  const tile = last === undefined ? null : forTile(document, last)
  return tile ?? forDashboard(document, apps)
}
