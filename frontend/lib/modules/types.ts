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

/**
 * Why a module is allowed (PRD-290 §5.1): the install's registered provider, the workspace's plan, the
 * operator's list (`MODULES_ALLOWED`), or because it is made only of data parts.
 */
export type ModuleAllowedBasis = 'provider' | 'plan' | 'operator' | 'data_only'

/** The allowed state: a flag that also says why while it is true; null while it is false. */
export interface ModuleAllowedFlag extends ModuleStateFlag {
  /** A server older than PRD-290 sends no field at all, which reads as no reason shown. */
  readonly basis?: ModuleAllowedBasis | null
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

/** The previous active key kept alive during a zero-downtime rotation overlap window. */
export interface ModulePreviousKeyState {
  readonly id: string
  readonly prefix: string
  /** ISO-8601 UTC timestamp when the overlap key expires automatically; null when unbounded. */
  readonly expires_at?: string | null
}

/** The module's key while it is on and has one; only a workspace manager is told. */
export interface ModuleKeyState {
  readonly id: string
  readonly prefix: string
  /** False after an upgrade changed the manifest's scopes: the key is never widened. */
  readonly scopes_match: boolean
  /** Present during a rotation overlap window until the previous key expires or is revoked. */
  readonly previous?: ModulePreviousKeyState | null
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

/** PRD-290 §5.2 — one thing switching the module on adds to the workspace. */
export type ModuleBroughtKind = 'agent' | 'playbook' | 'skill'

export interface ModuleBrought {
  readonly kind: ModuleBroughtKind
  readonly name: string
  /** An agent's or a Playbook's externalId; a skill's name. */
  readonly key: string
  /** An agent: the apps and plugins its document names (a server older than the review fix sends none). */
  readonly apps?: readonly string[]
  readonly plugins?: readonly string[]
  /** An agent: the shared persona it names, by slug; null when none. */
  readonly persona?: string | null
  /** An agent: whether it carries a prompt of its own. */
  readonly own_prompt?: boolean
  /** A skill: the module's agents it is given to, by name. */
  readonly given_to?: readonly string[]
  /** A skill: whether it is given to Auto. */
  readonly gives_to_auto?: boolean
}

/** One compared field of a copy with a newer default: the copy's value and the default's. */
export interface ModuleDefaultField {
  readonly field: string
  readonly current: unknown
  readonly default: unknown
}

/** PRD-290 US-103 — this workspace's copy of a module's agent or Playbook, whose module document is newer. */
export interface ModuleNewerDefault {
  readonly kind: 'agent' | 'playbook'
  readonly key: string
  readonly name: string
  readonly copy_id: number
  readonly copy_name: string
  readonly copy_version: string | null
  readonly new_version: string | null
  readonly fields: readonly ModuleDefaultField[]
}

/** PRD-297 US-202 — a tool pack the module brought that still needs a credential in this workspace. */
export interface ModulePackWaitingCredential {
  readonly name: string
  readonly title: string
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
  readonly allowed: ModuleAllowedFlag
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
  /** What switching on adds (agents, Playbooks, skills), shown before switching on (PRD-290 §5.2). */
  readonly brings: readonly ModuleBrought[]
  /** This workspace's copies whose module document is newer; never overwritten until replaced (US-103). */
  readonly newer_defaults: readonly ModuleNewerDefault[]
  /** Tool packs this module brought that are waiting for a credential in this workspace (PRD-297 US-202). */
  readonly packs_waiting_credential?: readonly ModulePackWaitingCredential[]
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

/** `POST /api/modules/{id}/key/rotate`: the row after rotation, and the newly minted secret (shown once). */
export interface ModuleRotateKeyResult {
  readonly module: ModuleRow
  readonly key: ModuleMintedKey
}

/** `POST /api/modules/{id}/key/revoke-previous`: the row after revoking the overlap key(s), and how many stopped. */
export interface ModuleRevokePreviousKeyResult {
  readonly module: ModuleRow
  readonly revoked_count: number
}

/** `POST /api/modules/{id}/install-request`: the Task filed, or the one already open. */
export interface ModuleInstallRequestResult {
  readonly task_id: number
  readonly number: string | null
  readonly already_filed: boolean
}

/** `POST /api/modules/{id}/defaults/{kind}/{key}/replace`: the row after, and what was replaced. */
export interface ModuleReplaceDefaultResult {
  readonly module: ModuleRow
  readonly replaced: {
    readonly kind: 'agent' | 'playbook'
    readonly key: string
    readonly copy_id: number
    readonly from_version: string | null
    readonly to_version: string | null
    readonly fields: readonly string[]
    /** What the replacement's cascade added: apps, plugins, skills. */
    readonly added?: readonly { readonly type: string; readonly name: string; readonly status: string }[]
  }
}

/**
 * `PUT /api/modules/{id}/package` (a system admin, PRD-288 D24): the module's manifest, the text of the files it
 * lists (path to text), its signature envelope (null when unsigned) and whether its services run on this install.
 */
export interface ModulePackageBody {
  readonly manifest: Readonly<Record<string, unknown>>
  readonly files: Readonly<Record<string, string>>
  readonly signature: Readonly<Record<string, unknown>> | null
  readonly services_confirmed: boolean
}

/** `PUT /api/modules/{id}/package`: the module's row for this workspace, or only its id when it has no row here. */
export type ModulePackageResult = Pick<ModuleRow, 'id'> & Partial<Omit<ModuleRow, 'id'>>
