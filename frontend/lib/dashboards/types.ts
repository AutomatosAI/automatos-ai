/**
 * PRD-300 §5.8, §5.10, §5.13 (US-209) — the shapes of every answer the dashboard routes give, as ./parse.ts and the
 * files beside it read them. Each one is read where it enters the browser; nothing here is trusted unread.
 */

export type Audience = 'managers' | 'workspace'

export type FeedStatus =
  | 'ok'
  | 'pending'
  | 'partial'
  | 'stale'
  | 'failed'
  | 'not_connected'
  | 'unavailable'
  | 'not_yours'

export type VersionStatus = 'shown' | 'waiting' | 'replaced' | 'refused' | 'withdrawn'

/** One component of a page: its id, its name and its own properties, as the server sent them. */
export interface PageComponent {
  readonly id: string
  readonly component: string
  readonly [property: string]: unknown
}

/**
 * A `createSurface` message's body: the keys a page message may have (§5.1). The components' properties, the data
 * model and the metadata are kept as sent: the library checks them.
 */
export interface PageSurfaceBody {
  readonly surfaceId: string
  readonly catalogId: string
  readonly components: readonly PageComponent[]
  readonly dataModel?: Readonly<Record<string, unknown>>
  readonly metadata?: Readonly<Record<string, unknown>>
}

/** A page document, or a read's message: one A2UI 1.0 `createSurface` message carrying its components. */
export interface PageMessage {
  readonly version: '1.0'
  readonly createSurface: PageSurfaceBody
}

/** `/data`'s message: the feeds' states at `/feeds`, for the surface the read drew. */
export interface DataMessage {
  readonly version: '1.0'
  readonly updateDataModel: {
    readonly surfaceId: string
    readonly path: string
    readonly value: Readonly<Record<string, unknown>>
  }
}

export type FeedSource =
  | { readonly kind: 'tool'; readonly app: string; readonly name: string }
  | { readonly kind: 'automatos'; readonly read: string; readonly name: string }
  | { readonly kind: 'module'; readonly module: string; readonly name: string }
  | { readonly kind: 'datasource'; readonly connection_id: string; readonly engine: string | null; readonly name: string }
  /** A stored definition that no longer passes its check: the server names no source (§5.8). */
  | { readonly kind: 'unchecked' }

/** What a feed asks for and what it shows, in core's words (§5.13). */
export interface FeedDescription {
  readonly asks: readonly string[]
  readonly shows: string
}

/** A feed's shaped data, as the server sent it: `{value…}`, `{points}`, `{rows}` or `{rows, total}`. */
export type FeedData = Readonly<Record<string, unknown>>

/** Optional visual threshold levels on a telemetry datasource feed (PRD-308 §5.4). */
export interface FeedThresholds {
  readonly warn?: number
  readonly critical?: number
}

export type AlertStatus = 'ok' | 'pending' | 'firing' | 'resolved'
export type AlertOp = 'gt' | 'gte' | 'lt' | 'lte'
export type AlertSeverity = 'warn' | 'critical'

/** One feed's state at `/feeds/<key>` (§5.8, §5.13, PRD-308 §5.4). */
export interface FeedState {
  readonly status: FeedStatus
  readonly source: FeedSource
  readonly fetched_at: string | null
  readonly every: number | null
  readonly error: string | null
  readonly data: FeedData | null
  readonly took_ms: number | null
  readonly tried_at: string | null
  readonly describe: FeedDescription
  readonly thresholds?: FeedThresholds | null
  readonly alert_status?: AlertStatus | null
  readonly alert_op?: AlertOp | null
  readonly alert_severity?: AlertSeverity | null
}

export type FeedStates = Readonly<Record<string, FeedState>>

/** A dashboard's own record. A name is a person's display name in the workspace, or null. */
export interface DashboardRecord {
  readonly id: string
  readonly title: string
  readonly described_as: string | null
  readonly audience: Audience
  readonly made_by_auto: boolean
  readonly created_at: string
  readonly updated_at: string
  readonly created_by_name: string | null
  readonly updated_by_name: string | null
}

/** One dashboard of `GET /api/dashboards`. `waiting` is null for a caller who is not a manager. */
export interface DashboardListItem extends DashboardRecord {
  readonly shown: boolean
  readonly waiting: boolean | null
  readonly can_approve: boolean
}

export interface WaitingVersion {
  readonly version: string
  readonly by_you: boolean
  readonly created_at: string
  readonly note: string | null
  readonly saved_by_name: string | null
}

/** What every write of a dashboard answers (`PUT …/version`, `PATCH`, approve, refuse, restore). */
export interface DashboardChange {
  readonly dashboard: DashboardRecord
  readonly can_change: boolean
  readonly needs_approval: boolean
  readonly can_approve: boolean
  readonly waiting: WaitingVersion | null
  readonly document: PageMessage | null
  /** The shown version's id (null while none is shown): what a save names as the version its change was made from. */
  readonly shown_version: string | null
  readonly catalogue: string
}

/** `GET /api/dashboards/{id}`: the write's answer, the read's messages, its feeds' states and when it refreshed. */
export interface DashboardAnswer extends DashboardChange {
  readonly messages: readonly PageMessage[]
  readonly refreshed_at: string | null
  /** The feeds' states of `messages[0]`'s data model, read: empty while no version is shown. */
  readonly feeds: FeedStates
}

/** `GET /api/dashboards/{id}/data`. */
export interface DashboardData {
  readonly messages: readonly DataMessage[]
  readonly refreshed_at: string | null
  /** The feeds' states of the first message, read. */
  readonly feeds: FeedStates
}

export interface VersionRow {
  readonly version: string
  readonly status: VersionStatus
  readonly note: string | null
  readonly created_at: string
  readonly by_you: boolean
  readonly saved_by_name: string | null
  readonly can_restore: boolean
}

export interface VersionDetail extends VersionRow {
  readonly document: PageMessage
}

export type ChangeKind = 'added' | 'removed' | 'changed'

/** One line of a comparison: a component (or `(page)` for the feeds) added, removed or changed. */
export interface PageChangeRow {
  readonly component: string
  readonly change: ChangeKind
  readonly props: readonly string[]
}

export interface ComparisonSide {
  readonly version: string | null
  readonly status: VersionStatus | null
  readonly created_at: string | null
  readonly document: PageMessage | null
}

export interface DashboardComparison {
  readonly left: ComparisonSide
  readonly right: ComparisonSide
  readonly changes: readonly PageChangeRow[]
}

export interface RefreshAnswer {
  readonly dashboard: string
  readonly feeds: readonly string[]
  readonly next_tick_seconds: number
}

export interface DeletedAnswer {
  readonly deleted: string
  readonly versions: number
}

export interface StarterApp {
  readonly app: string
  readonly label: string
  readonly connected: boolean
}

export interface Starter {
  readonly key: string
  readonly title: string
  readonly described_as: string
  readonly apps: readonly StarterApp[]
  readonly ready: boolean
  readonly document: PageMessage | null
}

/** `POST /api/dashboards/draft`: the checked document and its read, with the feeds' states read. */
export interface DraftAnswer {
  readonly document: PageMessage
  readonly messages: readonly PageMessage[]
  readonly feeds: FeedStates
}

/** The draft Auto hands over on a chat turn's `tool-data` frame (§5.13). */
export interface DashboardDraft {
  readonly title: string
  readonly described_as: string | null
  readonly document: PageMessage
  readonly dashboard_id: string | null
  /** For a draft of an existing dashboard: the version shown when it was drafted, which saving it names. */
  readonly base_version?: string
}

/** `GET /api/dashboards/catalogue`: the catalog document as served, and the catalogue in words. */
export interface CatalogueProperty {
  readonly name: string
  readonly required: boolean
  readonly binds: boolean
  readonly what: string
}

export interface CatalogueComponent {
  readonly name: string
  readonly on: 'any' | 'module'
  readonly properties: readonly CatalogueProperty[]
  readonly draws: string
}

export interface CatalogueAnswer {
  readonly catalogue: Readonly<Record<string, unknown>>
  readonly words: {
    readonly id: string
    readonly version: string
    readonly rules: readonly string[]
    readonly components: readonly CatalogueComponent[]
  }
}

/** `GET /api/dashboards/sources[?app=]`. Schemas and outlines are kept as served: a screen shows them. */
export interface NamedReadSource {
  readonly read: string
  readonly label: string
  readonly params: Readonly<Record<string, readonly string[]>>
  readonly outline: unknown
}

export interface ModuleTypeSource {
  readonly type: string
  readonly label: string
  readonly fields: readonly { readonly name: string; readonly label: string; readonly type: string }[]
}

export interface ModuleSource {
  readonly module: string
  readonly label: string
  readonly types: readonly ModuleTypeSource[]
}

export interface AppSource {
  readonly app: string
  readonly label: string
  readonly read_actions: number
}

export interface AppAction {
  readonly action: string
  readonly label: string
  readonly what: string
  readonly input: Readonly<Record<string, unknown>>
  readonly output: Readonly<Record<string, unknown>>
}

export interface DatasourceSource {
  readonly connection_id: string
  readonly name: string
  readonly engine: string
  readonly name_label: string
}

export interface SourcesAnswer {
  readonly automatos: readonly NamedReadSource[]
  readonly modules: readonly ModuleSource[]
  readonly apps: readonly AppSource[]
  readonly tools: { readonly available: boolean; readonly reason: string | null }
  readonly app: { readonly app: string; readonly label: string; readonly actions: readonly AppAction[] } | null
  readonly datasources: readonly DatasourceSource[]
  readonly telemetry_enabled: boolean
  readonly datasource?: unknown
}

export interface WorkspaceAlert {
  readonly id: number
  readonly fingerprint: string
  readonly alertname: string
  readonly severity: string
  readonly status: string
  readonly service: string | null
  readonly instance: string | null
  readonly labels: Readonly<Record<string, unknown>>
  readonly annotations: Readonly<Record<string, unknown>>
  readonly starts_at: string | null
  readonly ends_at: string | null
  readonly generator_url: string | null
  readonly created_at: string | null
  readonly updated_at: string | null
  readonly resolved_at: string | null
}

/** A page of the workspace's alerts: `count` is the page's length; `total` how many match the filters in all, and
 * `firing` how many of the severity asked for fire now, whatever the status asked for (FE-18). */
export interface WorkspaceAlertsAnswer {
  readonly alerts: readonly WorkspaceAlert[]
  readonly count: number
  readonly total: number
  readonly firing: number
}

/** `POST /api/dashboards/feeds/try`: one run of a feed, nothing stored. */
export interface FeedTrial {
  readonly status: FeedStatus
  readonly data: FeedData | null
  readonly outline: unknown
  readonly error: string | null
  readonly took_ms: number
  readonly keys_hidden: boolean
}

/** What making a dashboard sends (`POST /api/dashboards`). */
export interface NewDashboard {
  readonly title: string
  readonly document: PageMessage
  readonly described_as?: string
  readonly audience?: Audience
  readonly note?: string
  readonly made_by_auto?: boolean
}

/** What a change of title or audience sends (`PATCH`). */
export interface DashboardSettings {
  readonly title?: string
  readonly audience?: Audience
}
