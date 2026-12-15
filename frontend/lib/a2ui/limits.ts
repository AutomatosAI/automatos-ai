/**
 * PRD-300 §5.2 — the closed lists and caps of core's catalogue (orchestrator/services/a2ui_pages/catalogue.py,
 * formats.py), with no import of the A2UI library, so pure code (the edits of a page, its formats) can use them
 * anywhere, the server included. ./apis.ts builds the component schemas from them.
 */

/** The ten components a dashboard may hold, in the catalogue's own order (Section, List and Progress: Wave 2b). */
export const DASHBOARD_COMPONENT_NAMES = [
  'Stack', 'Columns', 'Heading', 'Text', 'Section', 'Stat', 'Chart', 'Table', 'List', 'Progress',
] as const
/** The five that read a feed: a tile. */
export const TILE_COMPONENT_NAMES = ['Stat', 'Chart', 'Table', 'List', 'Progress'] as const
/** The three that hold children. */
export const CONTAINER_NAMES = ['Stack', 'Columns', 'Section'] as const
/** The titled group, which never holds another of its kind at any depth (tree.py SECTION_IN_SECTION). */
export const SECTION = 'Section'
/** The six that show a module's records: only on a module's page (catalogue.py RECORD_COMPONENTS). */
export const RECORD_COMPONENT_NAMES = ['Tiles', 'RecordList', 'Record', 'RecordForm', 'Timeline', 'Button'] as const
/** Every component a module's page may hold (by_kind.py: a module's page may use every component). */
export const MODULE_PAGE_COMPONENT_NAMES = [...DASHBOARD_COMPONENT_NAMES, ...RECORD_COMPONENT_NAMES] as const
/** The four events a `Button` raises (actions.py BUTTON_EVENTS), each with the one name its context carries. */
export const BUTTON_EVENTS = {
  record_action: 'action',
  open_page: 'page',
  open_room: 'field',
  open_ticket: 'field',
} as const

/**
 * A Chart's kinds, in the catalogue's order (chart_kinds.py CHART_KINDS, the contract
 * orchestrator/contracts/a2ui-chart-kinds.json): the first four are the kinds every saved page holds, unchanged and
 * first, so `bar` stays the first; the other eleven came on 14 Dec 2026. ./chart-kinds.ts holds each kind's rules.
 */
export const CHART_KINDS = [
  'bar', 'line', 'area', 'parts',
  'bar-horizontal', 'bar-stacked', 'bar-line', 'area-stacked',
  'pie', 'donut', 'treemap', 'funnel', 'radar', 'scatter', 'heatmap',
] as const
export const TABLE_PRESENTATIONS = ['default', 'log'] as const
export const GOOD_DIRECTIONS = ['up', 'down', 'none'] as const
/** A List's status colours (catalogue.py STATUS_TONES, D22): which status words are good, a warning or bad. */
export const STATUS_TONES = ['good', 'warn', 'bad'] as const
/** date and datetime (D26): an ISO 8601 time written as its day, or its day and time of day (formats.py). */
export const FORMAT_STYLES = ['number', 'currency', 'percent', 'duration', 'date', 'datetime'] as const
/**
 * A part's width on a dashboard (D23, catalogue.py PART_WIDTHS and WIDTH_SPANS): how many of the grid's 12 columns it
 * spans. A part without one is full.
 */
export const PART_WIDTHS = ['quarter', 'third', 'half', 'two-thirds', 'full'] as const
export const GRID_COLUMNS = 12
export const WIDTH_SPANS = { quarter: 3, third: 4, half: 6, 'two-thirds': 8, full: 12 } as const
export const FULL_WIDTH = 'full'

export type DashboardComponentName = (typeof DASHBOARD_COMPONENT_NAMES)[number]
export type RecordComponentName = (typeof RECORD_COMPONENT_NAMES)[number]
export type ModulePageComponentName = (typeof MODULE_PAGE_COMPONENT_NAMES)[number]
export type ButtonEventName = keyof typeof BUTTON_EVENTS
export type TileComponentName = (typeof TILE_COMPONENT_NAMES)[number]
export type ChartKind = (typeof CHART_KINDS)[number]
export type TablePresentation = (typeof TABLE_PRESENTATIONS)[number]
export type GoodDirection = (typeof GOOD_DIRECTIONS)[number]
export type StatusTone = (typeof STATUS_TONES)[number]
export type FormatStyle = (typeof FORMAT_STYLES)[number]
export type PartWidth = (typeof PART_WIDTHS)[number]

export const LABEL_MAX = 60
export const HEADING_TEXT_MAX = 120
export const TEXT_MAX = 2000
export const STACK_CHILDREN = { min: 1, max: 20 } as const
export const COLUMNS_CHILDREN = { min: 2, max: 4 } as const
export const SERIES = { min: 1, max: 5 } as const
export const POINTS_MAX = 500
export const POINT_X_MAX = 64
/** A Stat's `trend`: at most 31 points, literal or bound (catalogue.py TREND_POINTS_MAX). */
export const TREND_POINTS_MAX = 31
export const TABLE_COLUMNS = { min: 1, max: 8 } as const
export const TABLE_ROWS_MAX = 50
export const TABLE_LIMIT = { min: 1, max: 50 } as const
export const CELL_TEXT_MAX = 500
/** Wave 2b (catalogue.py): a Section's title and children, a List's items and limit, a Progress's unit. */
export const SECTION_TITLE_MAX = 60
export const SECTION_CHILDREN = { min: 1, max: 20 } as const
export const LIST_ITEMS_MAX = 50
export const LIST_LIMIT = { min: 1, max: 50 } as const
export const UNIT_MAX = 16
/** A List's tones: at most 12 `{status, tone}`, each status word 1 to 60 characters (catalogue.py). */
export const TONES_MAX = 12
export const STATUS_WORD_MAX = 60
export const DIGITS_MAX = 6
/** Every number a page carries is within this, either side of zero (kinds.py NUMBER_LIMIT). */
export const NUMBER_LIMIT = 10 ** 15

/** A component's id, a feed's key, a table column's key: a lower-case letter, then up to 31 more. */
export const NAME_PATTERN = /^[a-z][a-z0-9_]{0,31}$/
export const NAME_MAX = 32
export const CURRENCY_PATTERN = /^[A-Z]{3}$/
/** A page of a module, as its manifest names it: a page's id is not a component's, so it keeps its hyphens. */
export const PAGE_ID_PATTERN = /^[a-z][a-z0-9-]{0,31}$/
export const PAGE_ID_MAX = 32

/** The caps of the record components (catalogue.py). */
export const TILES = { min: 1, max: 8 } as const
export const LIST_COLUMNS = { min: 1, max: 8 } as const
export const FILTERS_MAX = 6
export const RECORD_FIELDS = { min: 1, max: 40 } as const
/** A `where`: up to 40 fields, each to a plain value; text of up to 4,096 characters (SCALAR_TEXT_MAX). */
export const WHERE_MAX = 40
export const WHERE_TEXT_MAX = 4096
export const SORT_ORDERS = ['asc', 'desc'] as const

export const ROOT_ID = 'root'
/** Where a module's page keeps its lock: `createSurface.metadata.extensions.app_automatos_page.locked`. */
export const PAGE_EXTENSION = 'app_automatos_page'
export const LOCKED_KEY = 'locked'
export const COMPONENTS_MAX = 40
export const FEEDS_MAX = 12
/** Where a dashboard declares its feeds: `createSurface.metadata.extensions.app_automatos_feeds`. */
export const FEEDS_EXTENSION = 'app_automatos_feeds'
/** The data model's root of the feeds' states: `/feeds/<key>`. */
export const FEEDS_ROOT = 'feeds'
/** A tool feed's `every`: 300 to 86,400 seconds, 3,600 when left out (§5.5). */
export const EVERY = { min: 300, max: 86_400, standard: 3_600 } as const
