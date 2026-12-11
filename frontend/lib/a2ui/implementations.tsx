'use client'

/**
 * PRD-300 §5.14 (US-208, US-210) — the React implementation of each of the seven components a dashboard may hold,
 * one for each API of ./apis.ts, in the catalogue's order. Each hands its resolved properties to a view of
 * components/dashboards/tiles/: `Stat`, `Chart` and `Table` sit in the tile's frame, which reads their feed's state.
 *
 * Bound properties arrive resolved, and are `undefined` while the data model holds nothing at their path: every
 * view checks what it draws. The component's id comes from the binder's component context (the library's own
 * `context.componentModel.id`), so the page can say which tile is changed, selected or asked about.
 *
 * On a module's page (PRD-300 US-221) the same seven draw with the page's look (the surface's `look`): each part is
 * marked `dp-<id>` (`PartMark`), as a module's page always was.
 *
 * Client only: the A2UI libraries need a DOM.
 */
import { createComponentImplementation, type ReactCatalogComponent } from '@a2ui/react'

import { ChartView } from '@/components/dashboards/tiles/chart-view'
import {
  ColumnsView,
  HeadingView,
  PartMark,
  StackView,
  TextView,
  childIds,
} from '@/components/dashboards/tiles/layout-views'
import { StatView } from '@/components/dashboards/tiles/stat-view'
import { TableView } from '@/components/dashboards/tiles/table-view'
import { TileFrame } from '@/components/dashboards/tiles/tile-frame'

import { ChartApi, ColumnsApi, HeadingApi, StackApi, StatApi, TableApi, TextApi } from './apis'

/** The feed a tile names, or null for a tile whose values are written into the page. */
function feedOf(feed: string | undefined): string | null {
  return feed ?? null
}

export const DashboardStack = createComponentImplementation(StackApi, ({ props, buildChild, context }) => (
  <PartMark id={context.componentModel.id}>
    <StackView ids={childIds(props.children)} buildChild={buildChild} />
  </PartMark>
))

export const DashboardColumns = createComponentImplementation(ColumnsApi, ({ props, buildChild, context }) => (
  <PartMark id={context.componentModel.id}>
    <ColumnsView ids={childIds(props.children)} buildChild={buildChild} />
  </PartMark>
))

export const DashboardHeading = createComponentImplementation(HeadingApi, ({ props, context }) => (
  <PartMark id={context.componentModel.id}>
    <HeadingView text={props.text} />
  </PartMark>
))

export const DashboardText = createComponentImplementation(TextApi, ({ props, context }) => (
  <PartMark id={context.componentModel.id}>
    <TextView text={props.text} />
  </PartMark>
))

export const DashboardStat = createComponentImplementation(StatApi, ({ props, context }) => (
  <PartMark id={context.componentModel.id}>
    <TileFrame componentId={context.componentModel.id} label={props.label} feedKey={feedOf(props.feed)}>
      {({ showsFigures }) => (
        <StatView
          value={props.value}
          change={props.change}
          changeLabel={props.changeLabel}
          good={props.good}
          format={props.format}
          showsFigures={showsFigures}
        />
      )}
    </TileFrame>
  </PartMark>
))

export const DashboardChart = createComponentImplementation(ChartApi, ({ props, context }) => (
  <PartMark id={context.componentModel.id}>
    <TileFrame componentId={context.componentModel.id} label={props.label} feedKey={feedOf(props.feed)}>
      {({ showsFigures }) => (
        <ChartView label={props.label} kind={props.kind} series={props.series} format={props.format} showsFigures={showsFigures} />
      )}
    </TileFrame>
  </PartMark>
))

export const DashboardTable = createComponentImplementation(TableApi, ({ props, context }) => (
  <PartMark id={context.componentModel.id}>
    <TileFrame componentId={context.componentModel.id} label={props.label} feedKey={feedOf(props.feed)}>
      {({ feed, showsFigures }) => (
        <TableView columns={props.columns} rows={props.rows} limit={props.limit} data={feed?.data} showsFigures={showsFigures} />
      )}
    </TileFrame>
  </PartMark>
))

/** The seven implementations, in the catalogue's order. */
export const DASHBOARD_IMPLEMENTATIONS: readonly ReactCatalogComponent[] = [
  DashboardStack,
  DashboardColumns,
  DashboardHeading,
  DashboardText,
  DashboardStat,
  DashboardChart,
  DashboardTable,
]
