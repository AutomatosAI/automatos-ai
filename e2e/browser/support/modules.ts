import { createHash, randomBytes } from 'crypto'
import { expect, type APIRequestContext, type APIResponse, type Page, type Response } from '@playwright/test'

// PRD-288 Wave 2: a throwaway module on the lane's one backend, and the menu that shows it.
//
// A data-only module's manifest, built as services/module_host/manifest.py parse_manifest takes it (the
// `module` spec of services/marketplace_bundles/schema.py on the bundle envelope; mirrors
// orchestrator/tests/helpers_prd288_w1_modules.py): every body key present, the envelope's externalId 32
// hex characters, each listed file's sha256 computed here from its text, a namespace that is not reserved
// and holds no hyphen, and no scopes, so switching it on mints no key. Each call makes a new module id, so
// two projects, or a retried run, never touch the same module.
//
// The routes, as the Modules screen calls them (orchestrator/api/module_packages.py, api/modules.py); the
// local edition's operator is the install's super admin and the workspace's owner, and passes the step-up:
//
//   PUT    /api/modules/{id}/package   { manifest, files }   the module's row
//   POST   /api/modules/{id}/on        { scopes }            { module, key }
//   POST   /api/modules/{id}/off                             { module }
//   DELETE /api/modules/{id}/package                         { removed }
//
// And the menu: GET /api/menu (orchestrator/api/menu.py), which MenuLoader keeps in localStorage under
// `automatos.menu.<workspaceId>` (frontend/lib/menu/keep.ts), the workspace id read from
// `last_active_workspace` (frontend/lib/device-token.ts ACTIVE_WORKSPACE_STORAGE_KEY).

const BACKEND_URL = process.env.E2E_BACKEND_URL ?? 'http://localhost:8000'
const MODULES_URL = `${BACKEND_URL}/api/modules`

/** Not `automatos` (ids.py RESERVED_NAMESPACES), and no hyphen (NAMESPACE_GRAMMAR). */
export const LANE_NAMESPACE = 'browserlane'
/** A slug is a lower-case letter, then letters, digits or hyphens, never two hyphens in a row (ids.py SLUG_GRAMMAR); `m-` plus hex holds one hyphen. */
const SLUG_PREFIX = 'm-'
const UNIQUE_BYTES = 6
/** The bundle envelope's externalId: 32 hex characters (schema.py EXTERNAL_ID_PATTERN). */
const EXTERNAL_ID_BYTES = 16
const BUNDLE_SCHEMA = 1
const MODULE_TYPE = 'module'
const MODULE_SCHEMA = 'automatos-module/v1'
const VERSION = '0.1.0'
/** Any build satisfies it: a release is past 0.1.0, and any other build's version is not compared (core_version.py). */
const CORE_RANGE = '>=0.1.0'
const NAME_PREFIX = 'Lane module'
const DESCRIPTION = 'A throwaway data-only module the browser lane adds and removes.'
const CATEGORY = 'operations'
const ICON = 'box'
const PUBLISHER = 'Automatos browser lane'
/** A records part is data only (manifest.py SOCKET_FORMS); a data part lists 1 to 100 files. */
const RECORDS_SOCKET = 'records'
const DATA_FORM = 'data'
const RECORDS_PATH = 'records.json'
const RECORDS_TEXT = '{"format": "automatos-records/v1", "types": []}'
/** A `read` key is held from viewer up (modules/policy/roles.py module_key_held): the operator sees the module. */
const READ_KEY_NAME = 'read'
const KEY_SEPARATOR = ':'
const PAGE_PREFIX = '/m'
const STATE_OFF = 'off'
const STATE_ON = 'on'

const OK = 200
const MENU_PATH = '/api/menu'
const ACTIVE_WORKSPACE_KEY = 'last_active_workspace'
const KEPT_MENU_PREFIX = 'automatos.menu.'

/** A file a data part lists: its path and the sha256 of its UTF-8 text. */
interface ListedFile {
  readonly path: string
  readonly sha256: string
}

/** A module's manifest (§9.1) on the bundle envelope. */
export interface ModuleManifest {
  readonly bundle: number
  readonly type: string
  readonly externalId: string
  readonly version: string
  readonly name: string
  readonly description: string
  readonly category: string
  readonly icon: string
  readonly tags: readonly string[]
  readonly publisher: { readonly name: string }
  readonly module: {
    readonly schema: string
    readonly id: string
    readonly needs: { readonly core: string; readonly modules: readonly string[]; readonly optional: readonly string[] }
    readonly parts: readonly { readonly socket: string; readonly form: string; readonly files: readonly ListedFile[] }[]
    readonly permissions: readonly string[]
    readonly scopes: readonly string[]
  }
}

/** A throwaway module: its id and names, where its page is, its manifest and the files its package carries. */
export interface LaneModule {
  /** `<namespace>.<slug>` */
  readonly id: string
  readonly namespace: string
  readonly slug: string
  readonly name: string
  /** Its section's heading in the menu: the name in upper case (services/core_menu/document.py module_section). */
  readonly sectionLabel: string
  /** `/m/<namespace>/<slug>` (ids.py page_path) */
  readonly href: string
  readonly manifest: ModuleManifest
  readonly files: Readonly<Record<string, string>>
}

/** The parts of a module's row these helpers read (services/module_host/rows.py). */
export interface ModuleRowAnswer {
  readonly id: string
  readonly state: string
  readonly visible: boolean
}

/** The sha256 a manifest lists for a file of text `text`, in lower-case hex. */
export function sha256Of(text: string): string {
  return createHash('sha256').update(text, 'utf8').digest('hex')
}

/** A new data-only module with an id no other run uses, and no scopes. */
export function newLaneModule(): LaneModule {
  const unique = randomBytes(UNIQUE_BYTES).toString('hex')
  const slug = `${SLUG_PREFIX}${unique}`
  const id = `${LANE_NAMESPACE}.${slug}`
  const name = `${NAME_PREFIX} ${unique}`
  const files = { [RECORDS_PATH]: RECORDS_TEXT }
  const manifest: ModuleManifest = {
    bundle: BUNDLE_SCHEMA,
    type: MODULE_TYPE,
    externalId: randomBytes(EXTERNAL_ID_BYTES).toString('hex'),
    version: VERSION,
    name,
    description: DESCRIPTION,
    category: CATEGORY,
    icon: ICON,
    tags: [],
    publisher: { name: PUBLISHER },
    module: {
      schema: MODULE_SCHEMA,
      id,
      needs: { core: CORE_RANGE, modules: [], optional: [] },
      parts: [{ socket: RECORDS_SOCKET, form: DATA_FORM, files: [{ path: RECORDS_PATH, sha256: sha256Of(RECORDS_TEXT) }] }],
      permissions: [`${id}${KEY_SEPARATOR}${READ_KEY_NAME}`],
      scopes: [],
    },
  }
  return {
    id,
    namespace: LANE_NAMESPACE,
    slug,
    name,
    sectionLabel: name.toUpperCase(),
    href: `${PAGE_PREFIX}/${LANE_NAMESPACE}/${slug}`,
    manifest,
    files,
  }
}

/** Fails, with the answer's status and body, unless the route answered 2xx. */
async function expectOk(response: APIResponse, what: string): Promise<void> {
  expect(response.ok(), `${what} answered ${response.status()}: ${await response.text()}`).toBe(true)
}

/**
 * Adds the module's package (its manifest and every file), unsigned. Once the route answered ok the package
 * is stored, so the caller's cleanup starts right after this call; `expectAddedOff` then checks the answer.
 */
export async function addModulePackage(request: APIRequestContext, lane: LaneModule): Promise<ModuleRowAnswer> {
  const response = await request.put(`${MODULES_URL}/${lane.id}/package`, {
    data: { manifest: lane.manifest, files: lane.files },
  })
  await expectOk(response, `PUT /api/modules/${lane.id}/package`)
  return (await response.json()) as ModuleRowAnswer
}

/** A package added with every file is present and off in the workspace. */
export function expectAddedOff(row: ModuleRowAnswer): void {
  expect(row.state, 'a package added with every file is present and off').toBe(STATE_OFF)
}

/** Switches the module on in the workspace with the manifest's scopes (none, so no key is minted). */
export async function switchModuleOn(request: APIRequestContext, lane: LaneModule): Promise<void> {
  const response = await request.post(`${MODULES_URL}/${lane.id}/on`, { data: { scopes: lane.manifest.module.scopes } })
  await expectOk(response, `POST /api/modules/${lane.id}/on`)
  const answer = (await response.json()) as { readonly module: ModuleRowAnswer; readonly key: unknown }
  expect(answer.module.state, 'the module is on').toBe(STATE_ON)
  expect(answer.module.visible, "the operator holds the module's read key, so it sees it").toBe(true)
  expect(answer.key, 'a module with no scopes gets no key').toBeNull()
}

/** Switches the module off in the workspace. */
export async function switchModuleOff(request: APIRequestContext, lane: LaneModule): Promise<void> {
  const response = await request.post(`${MODULES_URL}/${lane.id}/off`)
  await expectOk(response, `POST /api/modules/${lane.id}/off`)
}

/** Removes the module's package from the install (it is then off everywhere, and unknown). */
export async function removeModulePackage(request: APIRequestContext, lane: LaneModule): Promise<void> {
  const response = await request.delete(`${MODULES_URL}/${lane.id}/package`)
  await expectOk(response, `DELETE /api/modules/${lane.id}/package`)
}

// --------------------------------------------------------------------------- the menu

/** The served menu's sections, as far as these specs read them (services/core_menu/document.py). */
export interface ServedMenu {
  readonly sections: readonly { readonly id: string; readonly entries: readonly unknown[] }[]
}

/** The page's next GET /api/menu answer; register it before the navigation that causes it. */
export function menuAnswered(page: Page): Promise<Response> {
  return page.waitForResponse((response) => new URL(response.url()).pathname === MENU_PATH && response.request().method() === 'GET')
}

/** The menu a GET /api/menu answer carries. */
export async function servedMenu(response: Response): Promise<ServedMenu> {
  expect(response.status(), `GET /api/menu answered ${response.status()}`).toBe(OK)
  return (await response.json()) as ServedMenu
}

/** How many entries the served menu's sections hold (the sidebar's menu, without the footer). */
export function sectionEntryCount(menu: ServedMenu): number {
  return menu.sections.reduce((count, section) => count + section.entries.length, 0)
}

/** The menu this browser keeps for its last used workspace, as stored text; empty when none is kept. */
export async function keptMenuText(page: Page): Promise<string> {
  return (await keptMenu(page)) ?? ''
}

/** The menu this browser keeps for its last used workspace, as stored; null when none is kept. */
export function keptMenu(page: Page): Promise<string | null> {
  return page.evaluate(({ workspaceKey, prefix }) => {
    const workspaceId = window.localStorage.getItem(workspaceKey)
    return workspaceId === null ? null : window.localStorage.getItem(`${prefix}${workspaceId}`)
  }, { workspaceKey: ACTIVE_WORKSPACE_KEY, prefix: KEPT_MENU_PREFIX })
}
