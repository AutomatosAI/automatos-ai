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
  ideaFromDatasource,
  ideasForTile,
  newIdeaFromApp,
  newIdeaFromDatasource,
} from '@/lib/dashboards/labels-tell-auto'
import type { DatasourceSource, PageMessage } from '@/lib/dashboards/types'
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
const DATASOURCE_SOURCE = 'datasource'

/** The apps the dashboard's tool feeds read, by key. */
export function appsRead(document: PageMessage): ReadonlySet<string> {
  return new Set(
    Object.values(feedsOf(document)).flatMap((feed) => {
      const app = isRecord(feed.source) ? feed.source.app : undefined
      return sourceKindOf(feed) === TOOL_SOURCE && isString(app) ? [app] : []
    }),
  )
}

/** The telemetry datasource connection IDs the dashboard's feeds read. */
export function datasourcesRead(document: PageMessage): ReadonlySet<string> {
  return new Set(
    Object.values(feedsOf(document)).flatMap((feed) => {
      const id = isRecord(feed.source) ? feed.source.connection_id : undefined
      return sourceKindOf(feed) === DATASOURCE_SOURCE && isString(id) ? [id] : []
    }),
  )
}

function forTile(document: PageMessage, id: string): ExampleChips | null {
  const part = componentOf(document, id)
  if (part === undefined || !isTile(part)) return null
  return { label: ideasForTile(tileLabelOf(document, id)), sentences: TILE_IDEAS[part.component] }
}

function forDashboard(
  document: PageMessage,
  apps: readonly ConnectedApp[],
  datasources: readonly DatasourceSource[],
): ExampleChips {
  const kinds = new Set(document.createSurface.components.filter(isTile).map((part) => part.component))
  const kindIdeas = [...kinds].map((kind) => KIND_IDEAS[kind])
  const readApps = appsRead(document)
  const readDs = datasourcesRead(document)
  const appIdeas = apps.filter((app) => !readApps.has(app.app)).map((app) => ideaFromApp(app.label))
  const dsIdeas = datasources.filter((ds) => !readDs.has(ds.connection_id)).map((ds) => ideaFromDatasource(ds.name))
  return { label: IDEAS_FROM_DASHBOARD, sentences: [...appIdeas, ...dsIdeas, ...kindIdeas].slice(0, MOST_CHIPS) }
}

/**
 * The chips for the bar: for the last attached tile on `document`, else for the dashboard, else (no document: a new
 * dashboard) from the connected apps and telemetry datasources.
 */
export function exampleChips(
  document: PageMessage | null,
  attached: readonly string[],
  apps: readonly ConnectedApp[],
  datasources: readonly DatasourceSource[] = [],
): ExampleChips {
  if (document === null) {
    const appIdeas = apps.map((app) => newIdeaFromApp(app.label))
    const dsIdeas = datasources.map((ds) => newIdeaFromDatasource(ds.name))
    const reservedApps = dsIdeas.length > 0 ? appIdeas.slice(0, 2) : appIdeas
    const overflowApps = dsIdeas.length > 0 ? appIdeas.slice(2) : []
    return {
      label: IDEAS_FROM_APPS,
      sentences: [DESCRIBE_EXAMPLE, ...reservedApps, ...dsIdeas, ...overflowApps].slice(0, MOST_CHIPS),
    }
  }
  const last = attached[attached.length - 1]
  const tile = last === undefined ? null : forTile(document, last)
  return tile ?? forDashboard(document, apps, datasources)
}
