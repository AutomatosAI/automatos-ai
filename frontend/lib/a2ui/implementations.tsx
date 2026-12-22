'use client'

/**
 * PRD-300 §5.14 (US-208, US-210, US-230 to US-232) — the React implementation of each of the ten components a
 * dashboard may hold, one for each API of ./apis.ts, in the catalogue's order. Each hands its resolved properties to a
 * view of components/dashboards/tiles/: `Stat`, `Chart`, `Table`, `List` and `Progress` sit in the tile's frame, which
 * reads their feed's state; `Section` draws its title over its children.
 *
 * A `Progress` says its target is set on the tile by a manager when the page holds the target as a number. It knows
 * that from what the renderer holds for it (`context.componentModel.properties.of`, the property as the message gave
 * it, before any binding is resolved), with no second reading of the message.
 *
 * A `Chart` says whether every series it holds is bound to the tile's own feed, from the same raw properties
 * (`series`, each one's `points` binding read by `boundFeedKey` of lib/dashboards/chart-edit.ts): only then may it say
 * how many of a telemetry feed's series it draws (components/dashboards/tiles/chart-notes.ts).
 *
 * More chart kinds (14 Dec 2026): a `Stat` hands on its `trend` (its points, written or bound and resolved as `value`
 * is) for the line under its figure, and a `Progress` its `ring`, a plain boolean, to draw its share as a ring.
 *
 * Bound properties arrive resolved, and are `undefined` while the data model holds nothing at their path: every
 * view checks what it draws. The component's id comes from the binder's component context (the library's own
 * `context.componentModel.id`), so the page can say which tile is changed, selected or asked about.
 *
 * On a module's page (PRD-300 US-221) the same ten draw with the page's look (the surface's `look`): each part is
 * marked `dp-<id>` (`PartMark`), as a module's page always was.
 *
 * Editing in place (PRD-300 D23): each part sits in a `GridSlot` with its own `width` (a `Stack` has none, so it is
 * full), which spans its columns when the part sits directly on a dashboard's grid and adds nothing anywhere else
 * (components/dashboards/tiles/grid-slot.tsx). While the dashboard is edited in place (D24) the slot draws the part
 * in the editor's frame, and a tile, a heading and a section draw their title as one that changes when clicked
 * (components/dashboards/tiles/part-editing.tsx); each is told its id for that.
 *
 * Client only: the A2UI libraries need a DOM.
 */
import { createComponentImplementation, type ReactCatalogComponent } from '@a2ui/react'

import { ChartView } from '@/components/dashboards/tiles/chart-view'
import { GridSlot } from '@/components/dashboards/tiles/grid-slot'
import {
  ColumnsView,
  HeadingView,
  PartMark,
  SectionView,
  StackView,
  TextView,
  childIds,
} from '@/components/dashboards/tiles/layout-views'
import { ListView } from '@/components/dashboards/tiles/list-view'
import { ProgressView } from '@/components/dashboards/tiles/progress-view'
import { StatView } from '@/components/dashboards/tiles/stat-view'
import { TableView } from '@/components/dashboards/tiles/table-view'
import { TileFrame } from '@/components/dashboards/tiles/tile-frame'
import { boundFeedKey } from '@/lib/dashboards/chart-edit'
import { isRecord } from '@/lib/described-pages/guards'

import {
  ChartApi,
  ColumnsApi,
  HeadingApi,
  ListApi,
  ProgressApi,
  SectionApi,
  StackApi,
  StatApi,
  TableApi,
  TextApi,
} from './apis'

/** The feed a tile names, or null for a tile whose values are written into the page. */
function feedOf(feed: string | undefined): string | null {
  return feed ?? null
}

export const DashboardStack = createComponentImplementation(StackApi, ({ props, buildChild, context }) => (
  <GridSlot id={context.componentModel.id} width={undefined}>
    <PartMark id={context.componentModel.id}>
      <StackView ids={childIds(props.children)} buildChild={buildChild} />
    </PartMark>
  </GridSlot>
))

export const DashboardColumns = createComponentImplementation(ColumnsApi, ({ props, buildChild, context }) => (
  <GridSlot id={context.componentModel.id} width={props.width}>
    <PartMark id={context.componentModel.id}>
      <ColumnsView ids={childIds(props.children)} buildChild={buildChild} />
    </PartMark>
  </GridSlot>
))

export const DashboardHeading = createComponentImplementation(HeadingApi, ({ props, context }) => (
  <GridSlot id={context.componentModel.id} width={props.width}>
    <PartMark id={context.componentModel.id}>
      <HeadingView id={context.componentModel.id} text={props.text} />
    </PartMark>
  </GridSlot>
))

export const DashboardText = createComponentImplementation(TextApi, ({ props, context }) => (
  <GridSlot id={context.componentModel.id} width={props.width}>
    <PartMark id={context.componentModel.id}>
      <TextView text={props.text} />
    </PartMark>
  </GridSlot>
))

export const DashboardSection = createComponentImplementation(SectionApi, ({ props, buildChild, context }) => (
  <GridSlot id={context.componentModel.id} width={props.width}>
    <PartMark id={context.componentModel.id}>
      <SectionView id={context.componentModel.id} title={props.title} ids={childIds(props.children)} buildChild={buildChild} />
    </PartMark>
  </GridSlot>
))

export const DashboardStat = createComponentImplementation(StatApi, ({ props, context }) => (
  <GridSlot id={context.componentModel.id} width={props.width}>
    <PartMark id={context.componentModel.id}>
      <TileFrame componentId={context.componentModel.id} label={props.label} feedKey={feedOf(props.feed)}>
        {({ feed, showsFigures }) => (
          <StatView
            value={props.value}
            change={props.change}
            changeLabel={props.changeLabel}
            good={props.good}
            format={props.format}
            trend={props.trend}
            thresholds={feed?.thresholds}
            alertStatus={feed?.alert_status}
            alertOp={feed?.alert_op}
            alertSeverity={feed?.alert_severity}
            showsFigures={showsFigures}
          />
        )}
      </TileFrame>
    </PartMark>
  </GridSlot>
))

/** True when the message binds every series of the chart, at least one, to the tile's own feed `feed`. */
function seriesOnOwnFeed(properties: Readonly<Record<string, unknown>>, feed: string | undefined): boolean {
  const series = properties.series
  if (feed === undefined || !Array.isArray(series) || series.length === 0) return false
  return series.every((entry: unknown) => isRecord(entry) && boundFeedKey(entry.points) === feed)
}

export const DashboardChart = createComponentImplementation(ChartApi, ({ props, context }) => (
  <GridSlot id={context.componentModel.id} width={props.width}>
    <PartMark id={context.componentModel.id}>
      <TileFrame componentId={context.componentModel.id} label={props.label} feedKey={feedOf(props.feed)}>
        {({ feed, showsFigures }) => (
          <ChartView label={props.label} kind={props.kind} series={props.series} format={props.format}
            colourEachBar={props.colourEachBar} thresholds={feed?.thresholds} showsFigures={showsFigures}
            seriesOnOwnFeed={seriesOnOwnFeed(context.componentModel.properties, props.feed)} />
        )}
      </TileFrame>
    </PartMark>
  </GridSlot>
))

export const DashboardTable = createComponentImplementation(TableApi, ({ props, context }) => (
  <GridSlot id={context.componentModel.id} width={props.width}>
    <PartMark id={context.componentModel.id}>
      <TileFrame componentId={context.componentModel.id} label={props.label} feedKey={feedOf(props.feed)}>
        {({ feed, showsFigures }) => (
          <TableView
            columns={props.columns}
            rows={props.rows}
            limit={props.limit}
            data={feed?.data}
            presentation={props.presentation}
            showsFigures={showsFigures}
          />
        )}
      </TileFrame>
    </PartMark>
  </GridSlot>
))

export const DashboardList = createComponentImplementation(ListApi, ({ props, context }) => (
  <GridSlot id={context.componentModel.id} width={props.width}>
    <PartMark id={context.componentModel.id}>
      <TileFrame componentId={context.componentModel.id} label={props.label} feedKey={feedOf(props.feed)}>
        {({ feed, showsFigures }) => (
          <ListView items={props.items} limit={props.limit} tones={props.tones} data={feed?.data} showsFigures={showsFigures} />
        )}
      </TileFrame>
    </PartMark>
  </GridSlot>
))

/** True when the message holds the target as a number, not a binding: a target set on the tile (D21). */
function targetOnTile(properties: Readonly<Record<string, unknown>>): boolean {
  return typeof properties.of === 'number'
}

export const DashboardProgress = createComponentImplementation(ProgressApi, ({ props, context }) => (
  <GridSlot id={context.componentModel.id} width={props.width}>
    <PartMark id={context.componentModel.id}>
      <TileFrame componentId={context.componentModel.id} label={props.label} feedKey={feedOf(props.feed)}>
        {({ showsFigures }) => (
          <ProgressView
            value={props.value}
            of={props.of}
            unit={props.unit}
            format={props.format}
            targetOnTile={targetOnTile(context.componentModel.properties)}
            ring={props.ring}
            showsFigures={showsFigures}
          />
        )}
      </TileFrame>
    </PartMark>
  </GridSlot>
))

/** The ten implementations, in the catalogue's order. */
export const DASHBOARD_IMPLEMENTATIONS: readonly ReactCatalogComponent[] = [
  DashboardStack,
  DashboardColumns,
  DashboardHeading,
  DashboardText,
  DashboardSection,
  DashboardStat,
  DashboardChart,
  DashboardTable,
  DashboardList,
  DashboardProgress,
]
