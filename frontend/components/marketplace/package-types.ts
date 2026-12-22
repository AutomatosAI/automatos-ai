/**
 * PRD-230 US-007 — shared types for the marketplace Packages tab + detail popup.
 *
 * A package is a curated bundle of EXISTING marketplace artifacts. These shapes
 * mirror the backend `MarketplacePackage.to_dict()` (read API) and the install
 * manifest returned by `platform_install_package` (`InstallManifest.to_dict()`).
 * Members carry OPTIONAL display metadata (`name`/`description`) alongside the
 * typed ref so the popup can render descriptions; the installer only reads
 * `type`/`ref`.
 */

export type MemberType = 'agent' | 'tool' | 'skill' | 'plugin' | 'playbook' | 'llm'

export interface PackageMember {
  type: MemberType | string
  ref?: string
  id?: string
  slug?: string
  name?: string
  description?: string
}

export interface RequiredConnect {
  app_name: string
  app_type?: string
  needs_oauth?: boolean
  /** Optional guidance shown in the setup summary (e.g. the Shopify two-step). */
  note?: string
}

export interface ReportTemplate {
  name?: string
  title?: string
  description?: string
}

export interface PackageSetupManifest {
  questions?: unknown[]
  required_connects?: Array<RequiredConnect | string>
  guide_steps?: Array<{ title?: string; description?: string } | string>
  report_templates?: Array<ReportTemplate | string>
}

export interface MarketplacePackage {
  id: string
  slug: string
  name: string
  description?: string
  vertical_tags: string[]
  matching: Record<string, unknown>
  members: PackageMember[]
  setup_manifest: PackageSetupManifest
  showcase: boolean
}

export interface InstallRegistration {
  type: string
  ref: string
  name: string
  status: string
  workspace_owned: boolean
  /** The plain sentence a model's answer gives: the model an agent copy was given, or what a model member needs (PRD-287 US-404). */
  message?: string | null
}

/** The install response — a success manifest, or an honest non-install payload
 * (over-quota plan conversation / one-package-during-onboarding). */
export interface PackageInstallResult {
  success: boolean
  slug?: string
  message?: string
  registrations?: InstallRegistration[]
  required_connects?: RequiredConnect[]
  warnings?: string[]
  added_count?: number
  // Honest non-install paths (D6 / D9)
  over_quota?: boolean
  onboarding_restricted?: boolean
  plan_recommendation?: string
  package_agents?: number
  max_agents?: number
  error?: string
}

/** Member types in display order, with the label + accent used across the tab. */
export const MEMBER_TYPE_ORDER: MemberType[] = [
  'agent',
  'playbook',
  'skill',
  'tool',
  'plugin',
  'llm',
]

export const MEMBER_TYPE_LABELS: Record<string, { singular: string; plural: string }> = {
  agent: { singular: 'Agent', plural: 'Agents' },
  playbook: { singular: 'Playbook', plural: 'Playbooks' },
  skill: { singular: 'Skill', plural: 'Skills' },
  tool: { singular: 'Tool', plural: 'Tools' },
  plugin: { singular: 'Plugin', plural: 'Plugins' },
  llm: { singular: 'LLM', plural: 'LLMs' },
}

/**
 * PRD-287 (D4): a package that lists a model installs nothing for it. The member list still names
 * the model, with this line: the model runs once the workspace has a key for its provider.
 */
export const MODEL_MEMBER_TYPE: MemberType = 'llm'
export const MODEL_MEMBER_NOTE = 'Needs a key for its provider. This package does not add it.'

/** What became of one member, by the status the answer gives it (services/package_installer.py). */
const REGISTRATION_WORDS: Readonly<Record<string, string>> = {
  installed: 'Added',
  cloned: 'Added',
  reactivated: 'Added',
  already_installed: 'Already added',
  failed: 'Not added',
  needs_key: 'Needs a key',
  no_install_needed: 'Ready to use',
  not_in_catalogue: 'Not in the model list',
}

/** A status in words; one this page does not know, without its underscores. */
export function registrationWord(status: string): string {
  return REGISTRATION_WORDS[status] ?? status.replace(/_/g, ' ')
}

export function memberRef(m: PackageMember): string {
  return String(m.ref ?? m.id ?? m.slug ?? '')
}

export function memberLabel(m: PackageMember): string {
  return m.name || memberRef(m) || m.type
}

/** Group members by type, preserving the display order above (unknown types last). */
export function groupMembersByType(
  members: PackageMember[],
): Array<{ type: string; members: PackageMember[] }> {
  const groups = new Map<string, PackageMember[]>()
  for (const m of members || []) {
    const t = m.type || 'other'
    if (!groups.has(t)) groups.set(t, [])
    groups.get(t)!.push(m)
  }
  const ordered: Array<{ type: string; members: PackageMember[] }> = []
  for (const t of MEMBER_TYPE_ORDER) {
    if (groups.has(t)) {
      ordered.push({ type: t, members: groups.get(t)! })
      groups.delete(t)
    }
  }
  // Any unknown types after the known ones, in insertion order.
  for (const [t, ms] of groups) ordered.push({ type: t, members: ms })
  return ordered
}

export function connectLabel(c: RequiredConnect | string): string {
  return typeof c === 'string' ? c : c.app_name
}

export function reportLabel(r: ReportTemplate | string): string {
  if (typeof r === 'string') return r
  return r.title || r.name || ''
}
