/**
 * PRD-300 §5.2 — the closed lists and caps of core's catalogue (orchestrator/services/a2ui_pages/catalogue.py,
 * formats.py), with no import of the A2UI library, so pure code (the edits of a page, its formats) can use them
 * anywhere, the server included. ./apis.ts builds the component schemas from them.
 */

/** The seven components a dashboard may hold, in the catalogue's own order. */
export const DASHBOARD_COMPONENT_NAMES = ['Stack', 'Columns', 'Heading', 'Text', 'Stat', 'Chart', 'Table'] as const
/** The three that read a feed: a tile. */
export const TILE_COMPONENT_NAMES = ['Stat', 'Chart', 'Table'] as const
/** The two that hold children. */
export const CONTAINER_NAMES = ['Stack', 'Columns'] as const

export const CHART_KINDS = ['bar', 'line', 'area', 'parts'] as const
export const GOOD_DIRECTIONS = ['up', 'down', 'none'] as const
export const FORMAT_STYLES = ['number', 'currency', 'percent', 'duration'] as const

export type DashboardComponentName = (typeof DASHBOARD_COMPONENT_NAMES)[number]
export type TileComponentName = (typeof TILE_COMPONENT_NAMES)[number]
export type ChartKind = (typeof CHART_KINDS)[number]
export type GoodDirection = (typeof GOOD_DIRECTIONS)[number]
export type FormatStyle = (typeof FORMAT_STYLES)[number]

export const LABEL_MAX = 60
export const HEADING_TEXT_MAX = 120
export const TEXT_MAX = 2000
export const STACK_CHILDREN = { min: 1, max: 20 } as const
export const COLUMNS_CHILDREN = { min: 2, max: 4 } as const
export const SERIES = { min: 1, max: 5 } as const
export const POINTS_MAX = 500
export const POINT_X_MAX = 64
export const TABLE_COLUMNS = { min: 1, max: 8 } as const
export const TABLE_ROWS_MAX = 50
export const TABLE_LIMIT = { min: 1, max: 50 } as const
export const CELL_TEXT_MAX = 500
export const DIGITS_MAX = 6
/** Every number a page carries is within this, either side of zero (kinds.py NUMBER_LIMIT). */
export const NUMBER_LIMIT = 10 ** 15

/** A component's id, a feed's key, a table column's key: a lower-case letter, then up to 31 more. */
export const NAME_PATTERN = /^[a-z][a-z0-9_]{0,31}$/
export const NAME_MAX = 32
export const CURRENCY_PATTERN = /^[A-Z]{3}$/

export const ROOT_ID = 'root'
export const COMPONENTS_MAX = 40
export const FEEDS_MAX = 12
/** Where a dashboard declares its feeds: `createSurface.metadata.extensions.app_automatos_feeds`. */
export const FEEDS_EXTENSION = 'app_automatos_feeds'
/** The data model's root of the feeds' states: `/feeds/<key>`. */
export const FEEDS_ROOT = 'feeds'
/** A tool feed's `every`: 300 to 86,400 seconds, 3,600 when left out (§5.5). */
export const EVERY = { min: 300, max: 86_400, standard: 3_600 } as const
