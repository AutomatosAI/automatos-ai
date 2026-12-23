/**
 * PRD-293 §4.1 and §4.3 (US-301, US-302) — Settings' sections: their five groups, their addresses, who has each
 * and how (to change it, or to read it), and where an old `/settings?tab=` link goes now.
 *
 * Every section is `/settings/<section>` (D8: path segments, one catch-all route, as the Command Center has,
 * lib/command-center/sections.ts). `/settings` itself opens the first section the person has on a wide screen and
 * the list on a phone. An address that names no section, or one the person does not have, is replaced with
 * `/settings`, never the 404.
 *
 * Old `?tab=` links are stored (Stripe's return addresses, notices, readiness fixes), so they are replaced with
 * their section's address for good, keeping every other parameter and the hash (`legacySettingsHref`).
 *
 * Pure: no React and no reads. The person's facts come from the caller (components/settings/shell).
 */
import { isWorkspaceManager } from '@/components/shared/page/manager-rule'
import type { WorkspaceRole } from '@/components/shared/page/manager-rule'

/** Settings, and the list on a phone. */
export const SETTINGS_HREF = '/settings'

export const SETTINGS_GROUP_IDS = ['you', 'workspace', 'connections', 'developer', 'platform'] as const
export type SettingsGroupId = (typeof SETTINGS_GROUP_IDS)[number]

export const SETTINGS_GROUP_LABELS: Readonly<Record<SettingsGroupId, string>> = Object.freeze({
  you: 'You',
  workspace: 'Workspace',
  connections: 'Connections',
  developer: 'Developer',
  platform: 'Platform',
})

/** Every section's address segment, in the order the list draws them (§4.1). */
export const SETTINGS_SECTION_IDS = [
  'profile', 'notifications', 'phones-devices', 'appearance',
  'auto', 'models', 'modules', 'workspace-appearance', 'limits', 'billing', 'move-workspace',
  'channels', 'credentials', 'voice', 'socials',
  'api-keys', 'webhooks', 'widget',
  'prompts', 'logging', 'blocked-actions', 'icons', 'session-mode', 'cloud-sync', 'about',
] as const
export type SettingsSectionId = (typeof SETTINGS_SECTION_IDS)[number]

/** Who a rule names: any member, a workspace manager (owner or admin, `workspace:manage`), the install's operator. */
export type SettingsAudience = 'everyone' | 'manager' | 'operator'

/** The edition gate a section waits on (`editionAllows`); `all` is every edition. */
export type SettingsEditionGate = 'all' | 'billing' | 'developer' | 'session-mode' | 'cloud-sync'

/** The icon a section's row draws, by name (components/settings/shell/settings-icons.ts maps it to Lucide). */
export type SettingsIconName =
  | 'user' | 'bell' | 'smartphone' | 'palette' | 'sparkles' | 'brain' | 'package' | 'credit-card'
  | 'arrow-left-right'
  | 'radio' | 'key' | 'mic' | 'share' | 'key-square' | 'webhook' | 'puzzle' | 'file-text' | 'gauge'
  | 'scroll-text' | 'shield-ban' | 'image' | 'terminal' | 'cloud' | 'info' | 'paintbrush'

export interface SettingsSection {
  readonly id: SettingsSectionId
  readonly group: SettingsGroupId
  readonly label: string
  /** The one line under the section's name. */
  readonly line: string
  readonly icon: SettingsIconName
  /** Who may change what the section holds. */
  readonly changedBy: SettingsAudience
  /** Who may open it at all; a reader who may not change it sees it read-only (D29). */
  readonly readBy: SettingsAudience
  readonly edition: SettingsEditionGate
  /** The section's settings in the register are the install's, so only the operator has rows for them (PRD-307). */
  readonly installSettings?: true
  /** Other words people look for it by (PRD-315 8.2): the searches find it by these after its name. Lower case. */
  readonly words?: readonly string[]
}

const YOURS = { changedBy: 'everyone', readBy: 'everyone' } as const
/** D29: managers change it; editors and viewers read it. */
const MANAGED = { changedBy: 'manager', readBy: 'everyone' } as const
/** D29: Credentials, Billing and the Developer group stay with managers. */
const MANAGERS_ONLY = { changedBy: 'manager', readBy: 'manager' } as const
const OPERATORS = { changedBy: 'operator', readBy: 'operator' } as const

/** What the look is made of: words for both Appearance sections. */
const LOOK_WORDS = ['style', 'colours', 'colors', 'fonts', 'density', 'motion'] as const

export const SETTINGS_SECTIONS: readonly SettingsSection[] = Object.freeze([
  { id: 'profile', group: 'you', label: 'Profile', icon: 'user', ...YOURS, edition: 'all',
    line: 'Who you are here: your name and your picture.' },
  { id: 'notifications', group: 'you', label: 'Notifications', icon: 'bell', ...YOURS, edition: 'all',
    line: 'Which events reach you, and where they are sent.' },
  { id: 'phones-devices', group: 'you', label: 'Phones & devices', icon: 'smartphone', ...YOURS, edition: 'all',
    line: 'The phones and browsers that use Automatos as you.' },
  { id: 'appearance', group: 'you', label: 'Appearance', icon: 'palette', ...YOURS, edition: 'all',
    line: 'How Automatos looks for you in this workspace: your theme and your look.',
    words: ['theme', 'look', ...LOOK_WORDS] },
  { id: 'auto', group: 'workspace', label: 'Auto', icon: 'sparkles', ...MANAGED, edition: 'all',
    line: 'The lead agent of this workspace: its model, how it writes, and what it may do on its own.' },
  { id: 'models', group: 'workspace', label: 'Models', icon: 'brain', ...MANAGED, edition: 'all',
    line: 'The model providers this workspace may use, and the key for each.', words: ['keys', 'providers'] },
  { id: 'modules', group: 'workspace', label: 'Modules', icon: 'package', ...MANAGED, edition: 'all',
    line: 'The modules this install offers, switched on or off for this workspace.' },
  { id: 'workspace-appearance', group: 'workspace', label: 'Appearance', icon: 'paintbrush', ...MANAGED, edition: 'all',
    line: 'The themes in this workspace, and the look every member starts from.',
    words: ['themes', 'look', 'workspace look', ...LOOK_WORDS] },
  { id: 'limits', group: 'workspace', label: 'Limits', icon: 'gauge', ...MANAGED, edition: 'all', installSettings: true,
    line: 'What this workspace may spend on models, and what happens at the limit.', words: ['budget', 'spending'] },
  { id: 'billing', group: 'workspace', label: 'Billing', icon: 'credit-card', ...MANAGERS_ONLY, edition: 'billing',
    line: 'The plan, the credits, the payment method and the invoices.', words: ['plans', 'credits', 'payment', 'invoices'] },
  { id: 'move-workspace', group: 'workspace', label: 'Move workspace', icon: 'arrow-left-right', ...MANAGERS_ONLY,
    edition: 'all', line: 'Export this workspace to one file, or import one into a self-hosted install.' },
  { id: 'channels', group: 'connections', label: 'Channels', icon: 'radio', ...MANAGED, edition: 'all',
    line: 'Where people reach Auto and where Auto reports: chat apps connected to this workspace.' },
  { id: 'credentials', group: 'connections', label: 'Credentials', icon: 'key', ...MANAGERS_ONLY, edition: 'all',
    line: 'The accounts and keys this workspace’s tools sign in with.' },
  { id: 'voice', group: 'connections', label: 'Voice', icon: 'mic', ...MANAGED, edition: 'all',
    line: 'Talking to Auto out loud.' },
  { id: 'socials', group: 'connections', label: 'Socials', icon: 'share', ...MANAGED, edition: 'all',
    line: 'Posting to social networks from this workspace.' },
  { id: 'api-keys', group: 'developer', label: 'API keys', icon: 'key-square', ...MANAGERS_ONLY, edition: 'all',
    line: 'Keys for the widget and for your own product’s backend.' },
  { id: 'webhooks', group: 'developer', label: 'Webhooks', icon: 'webhook', ...MANAGERS_ONLY, edition: 'developer',
    line: 'The address other services send this workspace’s events to.' },
  { id: 'widget', group: 'developer', label: 'Widget', icon: 'puzzle', ...MANAGERS_ONLY, edition: 'developer',
    line: 'The chat widget on your own sites.' },
  { id: 'prompts', group: 'platform', label: 'Prompts', icon: 'file-text', ...OPERATORS, edition: 'all',
    line: 'The instructions Automatos sends to its models.' },
  { id: 'logging', group: 'platform', label: 'Logging', icon: 'scroll-text', ...OPERATORS, edition: 'all',
    line: 'How much this install writes to its logs.' },
  { id: 'blocked-actions', group: 'platform', label: 'Blocked actions', icon: 'shield-ban', ...OPERATORS, edition: 'all',
    line: 'Tool actions no agent on this install may take.' },
  { id: 'icons', group: 'platform', label: 'Icons', icon: 'image', ...OPERATORS, edition: 'all',
    line: 'The icons this install shows across the app.' },
  { id: 'session-mode', group: 'platform', label: 'Session mode', icon: 'terminal', ...OPERATORS,
    edition: 'session-mode', line: 'Agents that run in a command-line tool on a paired computer.' },
  { id: 'cloud-sync', group: 'platform', label: 'Cloud sync', icon: 'cloud', ...OPERATORS, edition: 'cloud-sync',
    line: 'What this install takes from Automatos Cloud, and when it last did.' },
  { id: 'about', group: 'platform', label: 'About', icon: 'info', ...OPERATORS, edition: 'all',
    line: 'This install’s edition and version.' },
] satisfies readonly SettingsSection[])

const SECTION_BY_ID: Readonly<Record<SettingsSectionId, SettingsSection>> = Object.freeze(
  Object.fromEntries(SETTINGS_SECTIONS.map((section) => [section.id, section])) as Record<SettingsSectionId, SettingsSection>,
)

export function isSettingsSectionId(value: string): value is SettingsSectionId {
  return (SETTINGS_SECTION_IDS as readonly string[]).includes(value)
}

export function settingsSection(id: SettingsSectionId): SettingsSection {
  return SECTION_BY_ID[id]
}

// ---------------------------------------------------------------------------------------------------------------
// The person, and what they have
// ---------------------------------------------------------------------------------------------------------------

/**
 * What this install's edition offers, as the server says it (`GET /api/settings/edition`, read through
 * lib/settings/overview.ts): never a test of the build's edition in the browser.
 */
export interface SettingsEdition {
  readonly billing: boolean
  readonly sessionMode: boolean
  /** The install calls Automatos Cloud's Sync; whether the Sync is on is `SettingsHostedServices`. */
  readonly cloudSync: boolean
  /** Webhooks and Widget (D20). API keys is on every edition (22 Dec 2026). */
  readonly developer: boolean
  readonly multiPerson: boolean
  readonly profileEditable: boolean
}

/** What the install's Cloud sync status says. */
export interface SettingsHostedServices {
  /** The Cloud sync status says the Sync is on (asked only where the edition calls it). */
  readonly cloudSyncOn: boolean
}

export interface SettingsPerson {
  /** The person's role in the open workspace; undefined while none is known. */
  readonly role: WorkspaceRole | undefined
  /** The install's operator: a system admin (`useSystemRole().isAdmin`), every person on the local edition. */
  readonly isOperator: boolean
  readonly edition: SettingsEdition
  readonly hosted: SettingsHostedServices
}

export type SettingsAccess = 'edit' | 'read'

export interface SettingsSectionView {
  readonly section: SettingsSection
  readonly access: SettingsAccess
}

export interface SettingsGroupView {
  readonly id: SettingsGroupId
  readonly label: string
  readonly sections: readonly SettingsSectionView[]
}

type EditionFacts = Pick<SettingsPerson, 'edition' | 'hosted'>

/** D20, §4.1 (US-213): each gate is one fact of the server's edition read, never a role. */
const EDITION_GATES: Readonly<Record<SettingsEditionGate, (facts: EditionFacts) => boolean>> = {
  all: () => true,
  billing: ({ edition }) => edition.billing,
  developer: ({ edition }) => edition.developer,
  'session-mode': ({ edition }) => edition.sessionMode,
  'cloud-sync': ({ edition, hosted }) => edition.cloudSync && hosted.cloudSyncOn,
}

/** Whether this edition (and this install's hosted services) has a section with this gate. The one edition test. */
export function editionAllows(gate: SettingsEditionGate, facts: EditionFacts): boolean {
  return EDITION_GATES[gate](facts)
}

function isIn(audience: SettingsAudience, person: SettingsPerson): boolean {
  if (audience === 'everyone') return true
  if (audience === 'manager') return isWorkspaceManager(person.role)
  return person.isOperator
}

/** How the person has a section: `edit`, `read`, or null when it is not theirs (or not in this edition). */
export function settingsAccessOf(section: SettingsSection, person: SettingsPerson): SettingsAccess | null {
  if (!editionAllows(section.edition, person)) return null
  if (isIn(section.changedBy, person)) return 'edit'
  return isIn(section.readBy, person) ? 'read' : null
}

/** The sections the person has, in list order, each marked `edit` or `read`. */
export function settingsSectionsFor(person: SettingsPerson): readonly SettingsSectionView[] {
  return SETTINGS_SECTIONS.flatMap((section) => {
    const access = settingsAccessOf(section, person)
    return access === null ? [] : [{ section, access }]
  })
}

/** The groups the person has, in order, each with its sections; a group with none is left out. */
export function settingsGroupsFor(person: SettingsPerson): readonly SettingsGroupView[] {
  const sections = settingsSectionsFor(person)
  return SETTINGS_GROUP_IDS.flatMap((id) => {
    const inGroup = sections.filter((view) => view.section.group === id)
    return inGroup.length === 0 ? [] : [{ id, label: SETTINGS_GROUP_LABELS[id], sections: inGroup }]
  })
}

/** The section `/settings` opens on a wide screen: the first the person has (everyone has the You group). */
export function firstSettingsSection(person: SettingsPerson): SettingsSectionId {
  return settingsSectionsFor(person)[0]?.section.id ?? SETTINGS_SECTION_IDS[0]
}

// ---------------------------------------------------------------------------------------------------------------
// Addresses
// ---------------------------------------------------------------------------------------------------------------

const UNDER_SETTINGS = `${SETTINGS_HREF}/`
const QUERY_OR_HASH = /[?#]/
const TRAILING_SLASHES = /\/+$/

type ReadableParams = Pick<URLSearchParams, 'get' | 'toString'>

function hashPart(hash: string | null | undefined): string {
  const bare = (hash ?? '').replace(/^#/, '')
  return bare ? `#${bare}` : ''
}

function addressOf(path: string, query: URLSearchParams, hash: string | null | undefined): string {
  const search = query.toString()
  return `${path}${search ? `?${search}` : ''}${hashPart(hash)}`
}

export interface SettingsHrefOptions {
  readonly params?: Readonly<Record<string, string>>
  /** With or without its `#`. */
  readonly hash?: string
}

/** A section's address, with its query and hash: `settingsSectionHref('models', { hash: 'model-limit' })`. */
export function settingsSectionHref(section: SettingsSectionId, options: SettingsHrefOptions = {}): string {
  return addressOf(`${UNDER_SETTINGS}${section}`, new URLSearchParams(options.params ?? {}), options.hash)
}

/** The cards of the two Appearance pages an address can name (PRD-315 8.3). */
export const APPEARANCE_ANCHORS = Object.freeze({ theme: 'theme', themes: 'themes', look: 'look' })

/** A section, and the card of it an old address means. */
interface SectionPlace {
  readonly section: SettingsSectionId
  readonly hash?: string
}

/** PRD-315 8.3: the four sections the two Appearance pages took in, and where each is now. */
const MOVED_SECTIONS: ReadonlyMap<string, SectionPlace> = new Map([
  ['theme', { section: 'appearance', hash: APPEARANCE_ANCHORS.theme }],
  ['look', { section: 'appearance', hash: APPEARANCE_ANCHORS.look }],
  ['themes', { section: 'workspace-appearance', hash: APPEARANCE_ANCHORS.themes }],
  ['workspace-look', { section: 'workspace-appearance', hash: APPEARANCE_ANCHORS.look }],
])

/** The query parameter old links named their tab by. */
export const LEGACY_TAB_PARAM = 'tab'

/** §4.2, §4.3: each old tab and the section that took its place. */
const LEGACY_TABS: Readonly<Record<string, SettingsSectionId>> = Object.freeze({
  profile: 'profile',
  'session-mode': 'session-mode',
  orchestrator: 'auto',
  webhooks: 'webhooks',
  'api-keys': 'api-keys',
  models: 'models',
  'model-keys': 'models',
  billing: 'billing',
  credentials: 'credentials',
  channels: 'channels',
  notifications: 'notifications',
  'phones-devices': 'phones-devices',
  voice: 'voice',
  socials: 'socials',
  'automatos-cloud': 'cloud-sync',
  modules: 'modules',
  'widget-sdk': 'widget',
})
/** One tab once held both: a manager goes to the workspace's Appearance, anyone else to their own. */
const LEGACY_APPEARANCE_TAB = 'appearance'
/** The System Settings container: its sub-tabs are Platform sections now. */
const LEGACY_SYSTEM_SETTINGS_TAB = 'system-settings'

function firstPlatformSection(person: SettingsPerson | undefined): SettingsSectionId | null {
  if (!person) return SETTINGS_SECTIONS.find((section) => section.group === 'platform')?.id ?? null
  return settingsSectionsFor(person).find((view) => view.section.group === 'platform')?.section.id ?? null
}

function sectionOfLegacyTab(tab: string, person: SettingsPerson | undefined): SettingsSectionId | null {
  if (tab === LEGACY_APPEARANCE_TAB) return person && isWorkspaceManager(person.role) ? 'workspace-appearance' : 'appearance'
  if (tab === LEGACY_SYSTEM_SETTINGS_TAB) return firstPlatformSection(person)
  return LEGACY_TABS[tab] ?? (isSettingsSectionId(tab) ? tab : null)
}

function placeOfLegacyTab(tab: string, person: SettingsPerson | undefined): SectionPlace | null {
  const section = sectionOfLegacyTab(tab, person)
  return section === null ? MOVED_SECTIONS.get(tab) ?? null : { section }
}

/** The place's address, keeping the old address's query, and its hash when it had one. */
function placeHref(place: SectionPlace, query: URLSearchParams, hash: string | null | undefined): string {
  return addressOf(`${UNDER_SETTINGS}${place.section}`, query, hashPart(hash) || place.hash)
}

export interface LegacySettingsOptions {
  /** The old address's hash (`#model-limit`), kept. */
  readonly hash?: string | null
  /** When known: a section this person does not have goes to `/settings` instead. */
  readonly person?: SettingsPerson
}

/**
 * Where an old `/settings?tab=…` link goes now, or null when it carries no `tab`. The tab's section (§4.2, §4.3),
 * with every other parameter (`model`, `checkout`, `plan`) and the hash; `/settings` for an unknown tab, and, when
 * the person is known, for a section they do not have.
 */
export function legacySettingsHref(params: ReadableParams | null | undefined, options: LegacySettingsOptions = {}): string | null {
  if (!params) return null
  const tab = params.get(LEGACY_TAB_PARAM)
  if (tab === null) return null
  const place = placeOfLegacyTab(tab, options.person)
  if (place === null) return SETTINGS_HREF
  if (options.person && settingsAccessOf(SECTION_BY_ID[place.section], options.person) === null) return SETTINGS_HREF
  const rest = new URLSearchParams(params.toString())
  rest.delete(LEGACY_TAB_PARAM)
  return placeHref(place, rest, options.hash)
}

/** What an address shows: Settings itself, one section, or another address it must be replaced with. */
export type SettingsAddress =
  | { readonly kind: 'home' }
  | { readonly kind: 'section'; readonly section: SettingsSectionId }
  | { readonly kind: 'replace'; readonly href: string }

export interface SettingsLocation {
  readonly pathname: string | null | undefined
  readonly params?: ReadableParams | null
  readonly hash?: string | null
}

const HOME: SettingsAddress = { kind: 'home' }
const BACK_HOME: SettingsAddress = { kind: 'replace', href: SETTINGS_HREF }

/**
 * Where the person stands. `/settings` is home, unless it carries an old `?tab=` (replaced with its section's
 * address); `/settings/<section>` is that section when the person has it; the address of a section that moved into
 * another is replaced with its card there; any other address under `/settings` (an unknown section, one the person
 * lacks, a deeper path) is replaced with `/settings`.
 */
export function settingsAddressOf(location: SettingsLocation, person: SettingsPerson): SettingsAddress {
  const path = (location.pathname ?? '').split(QUERY_OR_HASH)[0].replace(TRAILING_SLASHES, '')
  if (path === SETTINGS_HREF) {
    const legacy = legacySettingsHref(location.params, { hash: location.hash, person })
    return legacy === null ? HOME : { kind: 'replace', href: legacy }
  }
  if (!path.startsWith(UNDER_SETTINGS)) return HOME
  const segment = path.slice(UNDER_SETTINGS.length)
  if (isSettingsSectionId(segment) && settingsAccessOf(SECTION_BY_ID[segment], person) !== null) {
    return { kind: 'section', section: segment }
  }
  const moved = MOVED_SECTIONS.get(segment)
  if (moved && settingsAccessOf(SECTION_BY_ID[moved.section], person) !== null) {
    return { kind: 'replace', href: placeHref(moved, new URLSearchParams(location.params?.toString() ?? ''), location.hash) }
  }
  return BACK_HOME
}
