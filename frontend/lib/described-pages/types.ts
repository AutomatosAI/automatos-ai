/**
 * PRD-288 §11.3, §11.4 and §11.6 — a module's records and its described pages, as the browser reads them.
 *
 * The names are the server's own (snake_case), so nothing is renamed between the wire and the screen.
 * Every answer is checked where it enters the browser (./parse.ts); a page document that is not one this
 * catalogue can draw is refused whole.
 */

export const PAGE_FORMAT = 'automatos-page/v1'
export const CATALOGUE_ID = 'automatos-catalogue/v1'

export type FieldType =
  | 'text'
  | 'long_text'
  | 'number'
  | 'boolean'
  | 'date'
  | 'datetime'
  | 'choice'
  | 'record'
  | 'maker'
  | 'room'

/** Who made a record (PRD-290 US-204): a `maker` field's value, filled by core, never set by anyone. */
export type MakerBy = 'person' | 'agent' | 'module'
export interface MakerValue {
  readonly by: MakerBy
  /** The person: the maker, or the person an agent acted for. */
  readonly person: number | null
  readonly agent: number | null
  readonly module: string | null
  /** The names the reader may see, when the server resolved them. */
  readonly names?: { readonly person: string | null; readonly agent: string | null }
}

/** A `room` field's value (PRD-297 US-103): title for a member, or only that there is a room for anyone else. */
export interface RoomValue {
  readonly member: boolean
  readonly title: string | null
}

export type FieldValue = string | number | boolean | null | MakerValue | RoomValue

/** One field of a record type (§11.1). */
export interface RecordField {
  readonly name: string
  readonly label: string
  readonly type: FieldType
  readonly required: boolean
  readonly sensitive: boolean
  readonly choices: readonly string[]
  /** The record type a `record` field points at; null on every other field. */
  readonly of: string | null
  /** 'module' when only the module's own key writes the field (PRD-290 US-204); absent otherwise. */
  readonly written_by?: 'module'
}

/** A record type as `GET /records` serves it to this caller (§11.3). */
export interface RecordTypeView {
  readonly name: string
  readonly label: string
  /** The `text` field a list and a link show for one record. */
  readonly title: string
  readonly evidence: boolean
  readonly fields: readonly RecordField[]
  readonly can_read: boolean
  readonly can_change: boolean
  /** Null for a type the caller may not read. */
  readonly count: number | null
}

/** Scalar value an action's `set` map assigns to a field. */
export type ActionSetValue = string | number | boolean | null

/** A declared action as `GET /records` serves it to this caller (§11.3, D38). */
export interface RecordActionView {
  readonly name: string
  readonly label: string
  /** The record type it acts on. */
  readonly type: string
  /** Fields and values the action sets when run; absent on servers older than the action-set field. */
  readonly set?: Readonly<Record<string, ActionSetValue>>
  readonly confirm: string | null
  readonly can_run: boolean
}

/** `GET /api/modules/{id}/records`. */
export interface RecordsAnswer {
  readonly module: string
  readonly types: readonly RecordTypeView[]
  readonly actions: readonly RecordActionView[]
  /** False, with the `reason`, while nothing may be written. */
  readonly writable: boolean
  readonly reason: string | null
  readonly exported_at: string | null
}

/** One record as §11.3 serves it; `withheld` names the sensitive fields left out for this caller. */
export interface ModuleRecord {
  readonly id: string
  readonly type: string
  readonly data: Readonly<Record<string, FieldValue>>
  readonly withheld: readonly string[]
  readonly created_at: string
  readonly updated_at: string
}

/** A page of records. */
export interface RecordsPage {
  readonly records: readonly ModuleRecord[]
  readonly next_cursor: string | null
}

/** A field of the type to the value it must equal. */
export type Where = Readonly<Record<string, string | number | boolean>>

export interface SortBy {
  readonly by: string
  readonly order: 'asc' | 'desc'
}

/** What `GET /records/{type}` takes on its query string. */
export interface RecordsQuery {
  readonly limit?: number
  readonly cursor?: string | null
  readonly sort?: string
  readonly order?: 'asc' | 'desc'
  readonly where?: Where
}

export interface TileSpec {
  readonly label: string
  readonly type: string
  readonly where?: Where
}

/** One component of a page document: a name from core's catalogue and that entry's properties (§11.4). */
export type PageComponent =
  | { readonly id: string; readonly component: 'Stack'; readonly children: readonly string[] }
  | { readonly id: string; readonly component: 'Columns'; readonly children: readonly string[] }
  | { readonly id: string; readonly component: 'Heading'; readonly text: string }
  | { readonly id: string; readonly component: 'Text'; readonly text: string }
  | { readonly id: string; readonly component: 'Tiles'; readonly tiles: readonly TileSpec[] }
  | {
      readonly id: string
      readonly component: 'RecordList'
      readonly type: string
      readonly columns: readonly string[]
      readonly filters?: readonly string[]
      readonly where?: Where
      readonly of?: string
      readonly sort?: SortBy
      readonly open?: string
      readonly create?: string
    }
  | { readonly id: string; readonly component: 'Record'; readonly type: string; readonly fields: readonly string[] }
  | {
      readonly id: string
      readonly component: 'RecordForm'
      readonly type: string
      readonly fields: readonly string[]
      readonly then?: string
    }
  | {
      readonly id: string
      readonly component: 'Timeline'
      readonly type: string
      readonly at: string
      readonly title: string
      readonly body?: string
      readonly of?: string
    }
  | {
      readonly id: string
      readonly component: 'Button'
      readonly label: string
      readonly action?: string
      /** A page's id, or (PRD-290 §5.6) the room or ticket a field of the record the page shows holds. */
      readonly open?: string | ButtonTarget
    }

/** PRD-290 §5.6 — a Button's room or ticket: the field of the record the page shows that holds its id. */
export type ButtonTarget = { readonly room: { readonly field: string } } | { readonly ticket: { readonly field: string } }

/** What the server says a page's room and ticket buttons open for one record and one viewer, by button id. */
export type PageOpen = { readonly room: string } | { readonly ticket: number }
export type PageOpens = Readonly<Record<string, PageOpen>>

export type ComponentName = PageComponent['component']

/** The one member of PageComponent a catalogue name draws. */
export type ComponentOf<N extends ComponentName> = Extract<PageComponent, { readonly component: N }>

/** One described page (§11.4). */
export interface PageDocument {
  readonly format: typeof PAGE_FORMAT
  readonly locked?: boolean
  readonly components: readonly PageComponent[]
}

/** A saved version that waits for another manager's approval (§11.6, D42). */
export interface WaitingVersion {
  readonly version: string
  readonly by_you: boolean
  readonly created_at: string
  readonly note: string | null
}

/** `GET /api/modules/{id}/pages/{page_id}` (§11.6). */
export interface ModulePageAnswer {
  readonly module: string
  readonly page: { readonly id: string; readonly path: string; readonly label: string; readonly href: string }
  readonly document: PageDocument
  readonly source: 'default' | 'workspace'
  readonly locked: boolean
  readonly can_change: boolean
  readonly needs_approval: boolean
  readonly default_digest: string
  readonly newer_default: boolean
  readonly stale: string | null
  readonly waiting: WaitingVersion | null
  readonly catalogue: string
}

/** One component's difference between two documents. */
export interface PageChange {
  readonly component: string
  readonly change: 'added' | 'removed' | 'changed'
  readonly props: readonly string[]
}

/** `GET …/compare?against=default|waiting`. */
export interface PageComparison {
  readonly left: { readonly name: string; readonly document: PageDocument }
  readonly right: { readonly name: string; readonly document: PageDocument }
  readonly changes: readonly PageChange[]
}

/** `POST /api/modules/{id}/records-export` (body `{cursor}`): at most 500 records at a time. */
export interface RecordsExportPage {
  readonly module: string
  readonly version: string
  readonly exported_at: string
  readonly types: readonly unknown[]
  readonly records: Readonly<Record<string, readonly ModuleRecord[]>>
  readonly next_cursor: string | null
}
