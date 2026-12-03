/**
 * PRD-288 Wave 1 — a module's row, as the module host's routes answer it (PRD-288 §9.3).
 *
 * `GET /api/modules` lists every module the install knows, each with its states for the caller's
 * workspace; `GET /api/modules/{id}` answers one. The names are the server's own (snake_case), so
 * nothing is renamed between the wire and the screen.
 */

/** The one word the Modules screen shows (§9.3): tried in this order, `read_only` before `off` and `on`. */
export type ModuleState = 'not_allowed' | 'not_present' | 'off' | 'on' | 'read_only'

/** A part's form (§9.1). */
export type ModulePartForm = 'data' | 'service' | 'built-in'

/** One of the three states (present, allowed, on) and, whenever it is false, a sentence for a person. */
export interface ModuleStateFlag {
  readonly value: boolean
  readonly reason: string | null
}

/** One page a `screens` part names: built-in (§10.4, D28) or described (§11.5, D40). */
export interface ModulePartPage {
  readonly id: string
  /** The page's path under `/m/<namespace>/<slug>/`: '' for the module's own page. */
  readonly path: string
  readonly label: string
  /** Whether the page has an entry in the module's section of the menu. */
  readonly menu: boolean
  /** `/m/<namespace>/<slug>`, or `/m/<namespace>/<slug>/<path>`. */
  readonly href: string
  /** A described page's document: the path of one of its data part's files. A built-in page has none. */
  readonly document?: string
}

/** One part of the module: the socket it fills, its form, its file names and the module it waits for. */
export interface ModulePart {
  readonly socket: string
  readonly form: ModulePartForm
  readonly files: readonly string[]
  /** The optional module this part waits for while it is left out; null when the part is in. */
  readonly left_out_for: string | null
  /**
   * The pages a `screens` part names: a built-in part's (§10.4) or a data part's (§11.5); an empty list
   * on any other part. A server older than Wave 2 sends no field at all, which reads as no pages.
   */
  readonly pages?: readonly ModulePartPage[]
}

/** The module's key while it is on and has one; only a workspace manager is told. */
export interface ModuleKeyState {
  readonly id: string
  readonly prefix: string
  /** False after an upgrade changed the manifest's scopes: the key is never widened. */
  readonly scopes_match: boolean
}

/** The open install request: a board Task in this workspace. */
export interface ModuleInstallRequest {
  readonly task_id: number
  /** The Task's number as the board shows it ("#0042"); null for a Task with none. */
  readonly number: string | null
}

export interface ModuleCoreVersion {
  readonly needs: string | null
  /** False on a build with no release version: the module's need could not be compared (D14). */
  readonly known: boolean
}

export interface ModuleNeeds {
  readonly modules: readonly string[]
  readonly optional: readonly string[]
}

/** A module's row (§9.3). */
export interface ModuleRow {
  /** `<namespace>.<slug>` */
  readonly id: string
  readonly name: string
  readonly description: string
  readonly icon: string
  readonly version: string
  readonly publisher: string
  /** False when no active signing key verified the package: the row says "Not reviewed". */
  readonly reviewed: boolean
  /** `/m/<namespace>/<slug>`, the module's own page. */
  readonly href: string
  readonly state: ModuleState
  readonly present: ModuleStateFlag
  readonly allowed: ModuleStateFlag
  readonly on: ModuleStateFlag
  readonly read_only: boolean
  /** Present, allowed and on, and the caller's role holds one of its permission keys (D16). */
  readonly visible: boolean
  readonly core_version: ModuleCoreVersion
  readonly needs: ModuleNeeds
  readonly parts: readonly ModulePart[]
  readonly permissions: readonly string[]
  /** What the module's key may do: exactly what "Switch on" shows and sends. */
  readonly scopes: readonly string[]
  readonly key: ModuleKeyState | null
  readonly install_request: ModuleInstallRequest | null
  /** The install's `MODULES_CONTACT` setting, shown under "Ask for it"; null when unset. */
  readonly contact: string | null
}

/** The new key's secret, answered once by `POST /api/modules/{id}/on`. */
export interface ModuleMintedKey {
  readonly id: string
  readonly prefix: string
  readonly secret: string
}

/** `POST /api/modules/{id}/on`: the row after the switch, and the key when the manifest lists scopes. */
export interface ModuleSwitchOnResult {
  readonly module: ModuleRow
  readonly key: ModuleMintedKey | null
}

/** `POST /api/modules/{id}/off`: the row after the switch; null when the module's package was removed. */
export interface ModuleSwitchOffResult {
  readonly module: ModuleRow | null
}

/** `POST /api/modules/{id}/install-request`: the Task filed, or the one already open. */
export interface ModuleInstallRequestResult {
  readonly task_id: number
  readonly number: string | null
  readonly already_filed: boolean
}
