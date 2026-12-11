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
 * A module's six record components are another wave's (US-221).
 */
import { z } from 'zod'
import { CommonSchemas } from '@a2ui/web_core/v1_0'

import {
  CELL_TEXT_MAX,
  CHART_KINDS,
  COLUMNS_CHILDREN,
  CURRENCY_PATTERN,
  DIGITS_MAX,
  FORMAT_STYLES,
  GOOD_DIRECTIONS,
  HEADING_TEXT_MAX,
  LABEL_MAX,
  NAME_MAX,
  NAME_PATTERN,
  NUMBER_LIMIT,
  POINTS_MAX,
  POINT_X_MAX,
  SERIES,
  STACK_CHILDREN,
  TABLE_COLUMNS,
  TABLE_LIMIT,
  TABLE_ROWS_MAX,
  TEXT_MAX,
} from './limits'

const CURRENCY_STYLE = 'currency'

/** A literal of `literal`'s kind, or exactly a binding to the page's data (kinds.py `Bindable`). */
function bindable<T extends z.ZodTypeAny>(literal: T) {
  return z.union([literal, CommonSchemas.DataBinding])
}

function children(range: { readonly min: number; readonly max: number }) {
  return z.array(CommonSchemas.ComponentId).min(range.min).max(range.max)
}

const label = z.string().min(1).max(LABEL_MAX)
const name = z.string().max(NAME_MAX).regex(NAME_PATTERN)
const number = z.number().min(-NUMBER_LIMIT).max(NUMBER_LIMIT)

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

const PointSchema = z.object({ x: z.union([z.string().max(POINT_X_MAX), number]), y: number }).strict()
const SeriesSchema = z.object({ label, points: bindable(z.array(PointSchema).max(POINTS_MAX)) }).strict()
const TableColumnSchema = z.object({ key: name, label, format: FormatSchema.optional() }).strict()
const CellSchema = z.union([z.string().max(CELL_TEXT_MAX), number, z.boolean()])
const RowSchema = z
  .record(name, CellSchema)
  .refine((row) => Object.keys(row).length <= TABLE_COLUMNS.max)

export const StackApi = {
  name: 'Stack' as const,
  schema: z.object({ children: children(STACK_CHILDREN) }).strict(),
}

export const ColumnsApi = {
  name: 'Columns' as const,
  schema: z.object({ children: children(COLUMNS_CHILDREN) }).strict(),
}

export const HeadingApi = {
  name: 'Heading' as const,
  schema: z.object({ text: bindable(z.string().min(1).max(HEADING_TEXT_MAX)) }).strict(),
}

export const TextApi = {
  name: 'Text' as const,
  schema: z.object({ text: bindable(z.string().min(1).max(TEXT_MAX)) }).strict(),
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
      format: FormatSchema.optional(),
      feed: name.optional(),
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
    })
    .strict(),
}

/** The seven components a dashboard may hold, in the catalogue's own order. */
export const DASHBOARD_APIS = [StackApi, ColumnsApi, HeadingApi, TextApi, StatApi, ChartApi, TableApi] as const

export type DashboardApi = (typeof DASHBOARD_APIS)[number]
export type PageFormat = z.infer<typeof FormatSchema>
