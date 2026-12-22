/**
 * PRD-300 §5.2, §5.14 (US-208) — the component APIs of core's catalogue that a dashboard may hold, as
 * `@a2ui/web_core` wants a component API: `{name, schema}`, the schema in zod.
 *
 * Each schema says what the server's table says (orchestrator/services/a2ui_pages/catalogue.py, kinds.py,
 * formats.py): the same property names in the same order, the same required ones, the same closed lists and caps,
 * and closed to any other property (`additionalProperties: false` there, `.strict()` here). The contract file
 * orchestrator/contracts/a2ui-pages-catalogue.json holds the two to each other (./__tests__/catalogue-contract.test.ts).
 *
 * Built from the library's own common schemas, so its binder resolves them:
 * - a container's `children` is a list of `ComponentId`s, as the server writes it (an array of
 *   `common_types.json#/$defs/ComponentId`, PRD §11): the binder hands an implementation the list of ids;
 * - a property that binds (`text`, `value`, `change`, a series' `points`, `rows`) is its literal or a
 *   `DataBinding`, `{"@path": …}`: the binder hands an implementation the value at that path. Nothing is a
 *   function call: the catalogue has no functions.
 *
 * `feed` is plain text: the key of a feed the dashboard declares, read by the tile's frame, never bound.
 *
 * Wave 2b (US-230 to US-232) adds three: `Section`, a titled group whose `children` are ids as a `Stack`'s, its title
 * never a binding; `List`, whose `items` bind as a `Table`'s `rows` do, each item `{title, second?, status?, time?}`
 * of table cells and no tone of its own, and whose optional `tones` (D22) maps up to 12 status words, each once
 * (compared as ../dashboards/status-tones.ts folds them), to good, warn or bad, never a binding; `Progress`, whose
 * `value` and target `of` each bind (D21).
 *
 * Editing in place (D23): every component that can sit under the root `Stack` or a `Section` takes an optional
 * `width`, one of five names (catalogue.py WIDTH_PROP), never a binding. `Stack` and the record components take none.
 *
 * A `Chart` takes an optional `colourEachBar` (12 Dec), a plain boolean, never a binding: left out is off, so every
 * saved page draws as before. It is honoured on `bar` with one series (each bar the next of the theme's chart colours,
 * as the parts of a whole are) and ignored on any other kind, so switching the kind away and back keeps it.
 *
 * More chart kinds (14 Dec 2026): a Chart's `kind` is one of fifteen (./chart-kinds.ts says what each takes); a point
 * may carry `group` and `label`; a `Stat` takes an optional `trend`, its recent course as up to 31 points or a binding
 * to its own feed's `/data/trend`; a `Progress` takes an optional `ring`, a plain boolean, never a binding, that draws
 * the share as a ring. All three are optional, so every saved page reads as before.
 *
 * A module's six record components (US-221) bind nothing. A `Button`'s `action` is A2UI's own `Action` in its event
 * form only (actions.py): one of four names, each with its closed context. Each form is an object whose one key is
 * `event`, so the library's binder hands the implementation a function that raises the event to the page's host.
 */
import { z } from 'zod'
import { CommonSchemas } from '@a2ui/web_core/v1_0'

import { isStatusWord, wordsAreDistinct } from '@/lib/dashboards/status-tones'

import {
  CELL_TEXT_MAX,
  CHART_KINDS,
  COLUMNS_CHILDREN,
  CURRENCY_PATTERN,
  DIGITS_MAX,
  FILTERS_MAX,
  FORMAT_STYLES,
  GOOD_DIRECTIONS,
  HEADING_TEXT_MAX,
  LABEL_MAX,
  LIST_COLUMNS,
  LIST_ITEMS_MAX,
  LIST_LIMIT,
  NAME_MAX,
  NAME_PATTERN,
  NUMBER_LIMIT,
  PAGE_ID_MAX,
  PART_WIDTHS,
  PAGE_ID_PATTERN,
  POINTS_MAX,
  POINT_X_MAX,
  RECORD_FIELDS,
  SECTION_CHILDREN,
  SECTION_TITLE_MAX,
  SERIES,
  SORT_ORDERS,
  STACK_CHILDREN,
  STATUS_TONES,
  TABLE_COLUMNS,
  TABLE_LIMIT,
  TABLE_PRESENTATIONS,
  TABLE_ROWS_MAX,
  TEXT_MAX,
  TILES,
  TONES_MAX,
  TREND_POINTS_MAX,
  UNIT_MAX,
  WHERE_MAX,
  WHERE_TEXT_MAX,
} from './limits'

const CURRENCY_STYLE = 'currency'

/** A literal of `literal`'s kind, or exactly a binding to the page's data (kinds.py `Bindable`). */
function bindable<T extends z.ZodTypeAny>(literal: T) {
  return z.union([literal, CommonSchemas.DataBinding])
}

function children(range: { readonly min: number; readonly max: number }) {
  return z.array(CommonSchemas.ComponentId).min(range.min).max(range.max)
}

/**
 * Text of `min` to `max` characters, counted as the server counts them (Python's `len`: code points), so 100 emoji
 * are 100 and not 200.
 */
function text(min: number, max: number) {
  return z.string().refine((value) => {
    const length = Array.from(value).length
    return length >= min && length <= max
  })
}

const label = text(1, LABEL_MAX)
const name = z.string().max(NAME_MAX).regex(NAME_PATTERN)
const number = z.number().min(-NUMBER_LIMIT).max(NUMBER_LIMIT)
/** A part's width on a dashboard's grid (D23): optional, one of the five names, never a binding. */
const width = z.enum(PART_WIDTHS).optional()

/** `{style, currency?, digits?, compact?}`: a currency exactly when the style is currency (formats.py). */
export const FormatSchema = z
  .object({
    style: z.enum(FORMAT_STYLES),
    currency: z.string().length(3).regex(CURRENCY_PATTERN).optional(),
    digits: z.number().int().min(0).max(DIGITS_MAX).optional(),
    compact: z.boolean().optional(),
  })
  .strict()
  .refine((format) => (format.style === CURRENCY_STYLE) === (format.currency !== undefined))

/**
 * A point (catalogue.py POINT): `x` and `y`, and two optional keys every kind but these ignores: `group`, a
 * heatmap's row or a stack's segment, and `label`, a scatter point's name. `y` is a number for every kind.
 */
const pointKey = z.union([text(0, POINT_X_MAX), number])
const PointSchema = z.object({ x: pointKey, y: number, group: pointKey.optional(), label: pointKey.optional() }).strict()
const SeriesSchema = z.object({ label, points: bindable(z.array(PointSchema).max(POINTS_MAX)) }).strict()
const TableColumnSchema = z.object({ key: name, label, format: FormatSchema.optional() }).strict()
const CellSchema = z.union([text(0, CELL_TEXT_MAX), number, z.boolean()])
const RowSchema = z
  .record(name, CellSchema)
  .refine((row) => Object.keys(row).length <= TABLE_COLUMNS.max)
/** A List's item: four table cells, only the title required, and no other key (catalogue.py LIST_ITEM). */
const ListItemSchema = z
  .object({ title: CellSchema, second: CellSchema.optional(), status: CellSchema.optional(), time: CellSchema.optional() })
  .strict()
/** A List's tones: each `{status, tone}`, the word a label's kind of text, each word once; never a binding (catalogue.py TONES_PROP). */
const ToneSchema = z.object({ status: z.string().refine(isStatusWord), tone: z.enum(STATUS_TONES) }).strict()
const TonesSchema = z.array(ToneSchema).max(TONES_MAX).refine(wordsAreDistinct)

export const StackApi = {
  name: 'Stack' as const,
  schema: z.object({ children: children(STACK_CHILDREN) }).strict(),
}

export const ColumnsApi = {
  name: 'Columns' as const,
  schema: z.object({ children: children(COLUMNS_CHILDREN), width }).strict(),
}

export const HeadingApi = {
  name: 'Heading' as const,
  schema: z.object({ text: bindable(text(1, HEADING_TEXT_MAX)), width }).strict(),
}

export const TextApi = {
  name: 'Text' as const,
  schema: z.object({ text: bindable(text(1, TEXT_MAX)), width }).strict(),
}

export const SectionApi = {
  name: 'Section' as const,
  schema: z.object({ title: text(1, SECTION_TITLE_MAX), children: children(SECTION_CHILDREN), width }).strict(),
}

export const StatApi = {
  name: 'Stat' as const,
  schema: z
    .object({
      label,
      value: bindable(number),
      change: bindable(number).optional(),
      changeLabel: label.optional(),
      good: z.enum(GOOD_DIRECTIONS).optional(),
      trend: bindable(z.array(PointSchema).max(TREND_POINTS_MAX)).optional(),
      format: FormatSchema.optional(),
      feed: name.optional(),
      width,
    })
    .strict(),
}

export const ChartApi = {
  name: 'Chart' as const,
  schema: z
    .object({
      label,
      kind: z.enum(CHART_KINDS),
      series: z.array(SeriesSchema).min(SERIES.min).max(SERIES.max),
      format: FormatSchema.optional(),
      feed: name.optional(),
      colourEachBar: z.boolean().optional(),
      width,
    })
    .strict(),
}

export const TableApi = {
  name: 'Table' as const,
  schema: z
    .object({
      label,
      columns: z.array(TableColumnSchema).min(TABLE_COLUMNS.min).max(TABLE_COLUMNS.max),
      rows: bindable(z.array(RowSchema).max(TABLE_ROWS_MAX)),
      limit: z.number().int().min(TABLE_LIMIT.min).max(TABLE_LIMIT.max).optional(),
      feed: name.optional(),
      presentation: z.enum(TABLE_PRESENTATIONS).optional(),
      width,
    })
    .strict(),
}

export const ListApi = {
  name: 'List' as const,
  schema: z
    .object({
      label,
      items: bindable(z.array(ListItemSchema).max(LIST_ITEMS_MAX)),
      limit: z.number().int().min(LIST_LIMIT.min).max(LIST_LIMIT.max).optional(),
      tones: TonesSchema.optional(),
      feed: name.optional(),
      width,
    })
    .strict(),
}

export const ProgressApi = {
  name: 'Progress' as const,
  schema: z
    .object({
      label,
      value: bindable(number),
      of: bindable(number),
      unit: text(1, UNIT_MAX).optional(),
      ring: z.boolean().optional(),
      format: FormatSchema.optional(),
      feed: name.optional(),
      width,
    })
    .strict(),
}

/** The ten components a dashboard may hold, in the catalogue's own order. */
export const DASHBOARD_APIS = [
  StackApi,
  ColumnsApi,
  HeadingApi,
  TextApi,
  SectionApi,
  StatApi,
  ChartApi,
  TableApi,
  ListApi,
  ProgressApi,
] as const

export type DashboardApi = (typeof DASHBOARD_APIS)[number]

const page = z.string().max(PAGE_ID_MAX).regex(PAGE_ID_PATTERN)
const names = (range: { readonly min: number; readonly max: number }) => z.array(name).min(range.min).max(range.max)
const WhereSchema = z
  .record(name, z.union([text(0, WHERE_TEXT_MAX), number, z.boolean()]))
  .refine((where) => Object.keys(where).length <= WHERE_MAX)
const TileSchema = z.object({ label, type: name, where: WhereSchema.optional() }).strict()
const SortSchema = z.object({ by: name, order: z.enum(SORT_ORDERS) }).strict()

/** One of a Button's four events: `{event: {name, context}}`, the context closed to the names it carries. */
function buttonEvent<N extends string, C extends z.ZodRawShape>(eventName: N, context: C) {
  const event = z.object({ name: z.literal(eventName), context: z.object(context).strict() }).strict()
  return z.object({ event }).strict()
}

export const ButtonActionSchema = z.union([
  buttonEvent('record_action', { action: name }),
  buttonEvent('open_page', { page }),
  buttonEvent('open_room', { field: name }),
  buttonEvent('open_ticket', { field: name }),
])

export const TilesApi = {
  name: 'Tiles' as const,
  schema: z.object({ tiles: z.array(TileSchema).min(TILES.min).max(TILES.max) }).strict(),
}

export const RecordListApi = {
  name: 'RecordList' as const,
  schema: z
    .object({
      type: name,
      columns: names(LIST_COLUMNS),
      filters: z.array(name).max(FILTERS_MAX).optional(),
      where: WhereSchema.optional(),
      of: name.optional(),
      sort: SortSchema.optional(),
      open: page.optional(),
      create: page.optional(),
    })
    .strict(),
}

export const RecordApi = {
  name: 'Record' as const,
  schema: z.object({ type: name, fields: names(RECORD_FIELDS) }).strict(),
}

export const RecordFormApi = {
  name: 'RecordForm' as const,
  schema: z.object({ type: name, fields: names(RECORD_FIELDS), then: page.optional() }).strict(),
}

export const TimelineApi = {
  name: 'Timeline' as const,
  schema: z.object({ type: name, at: name, title: name, body: name.optional(), of: name.optional() }).strict(),
}

export const ButtonApi = {
  name: 'Button' as const,
  schema: z.object({ label, action: ButtonActionSchema }).strict(),
}

/** The six components that show a module's records, only on a module's page, in the catalogue's order. */
export const RECORD_APIS = [TilesApi, RecordListApi, RecordApi, RecordFormApi, TimelineApi, ButtonApi] as const

/** Every component of core's catalogue, in its own order: what a module's page may hold. */
export const PAGE_APIS = [...DASHBOARD_APIS, ...RECORD_APIS] as const
export type PageFormat = z.infer<typeof FormatSchema>
