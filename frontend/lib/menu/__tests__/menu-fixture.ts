/**
 * PRD-288 §9.4 — the menu core serves, as test data: core's whole menu (Studio's eleven entries
 * in three groups, Docs and Settings at the foot) as an admin on the hosted edition sees it, one
 * module's section, and helpers that cut or extend it the way core does for a member, the local
 * edition or a plan. Every menu test draws from here.
 */
import type { MenuDocument, MenuEntry, MenuSection } from '../types'

interface EntrySpec {
  readonly id: string
  readonly label: string
  readonly short_label: string
  readonly description: string | null
  readonly href: string
  readonly icon: string
  readonly icon_key: string | null
  readonly match: readonly string[]
  readonly external?: boolean
}

function entry(spec: EntrySpec): MenuEntry {
  return { ...spec, external: spec.external ?? false }
}

export const OPERATIONS: MenuSection = {
  id: 'operations',
  label: 'OPERATIONS',
  module: null,
  entries: [
    entry({ id: 'chat', label: 'Chat', short_label: 'Chat', description: 'Your AI workspace', href: '/chat', icon: 'messages-square', icon_key: 'nav_chat', match: ['/chat'] }),
    entry({ id: 'cmd', label: 'Command Centre', short_label: 'Command Center', description: 'Your AI workforce at a glance', href: '/command-center', icon: 'layout-dashboard', icon_key: 'nav_activity', match: ['/command-center', '/activity'] }),
    entry({ id: 'assign', label: 'Assignments', short_label: 'Assignments', description: 'Plan, schedule & orchestrate', href: '/assignments', icon: 'clipboard-list', icon_key: 'nav_assignments', match: ['/assignments', '/missions/', '/playbooks'] }),
    entry({ id: 'deliv', label: 'Deliverables', short_label: 'Deliverables', description: 'Files, code & agent output', href: '/deliverables', icon: 'package', icon_key: 'nav_workspace', match: ['/deliverables'] }),
  ],
}

export const WORKFORCE: MenuSection = {
  id: 'workforce',
  label: 'WORKFORCE',
  module: null,
  entries: [
    entry({ id: 'agents', label: 'Agent Management', short_label: 'Agents', description: 'Manage AI agents and skills', href: '/agents', icon: 'bot', icon_key: 'nav_agents', match: ['/agents'] }),
    entry({ id: 'tools', label: 'Tools & Integrations', short_label: 'Tools', description: 'Development and utility tools', href: '/tools', icon: 'plug-zap', icon_key: 'nav_tools', match: ['/tools'] }),
    entry({ id: 'kb', label: 'Knowledge Base', short_label: 'Knowledge', description: 'Documents, databases & code', href: '/documents', icon: 'library', icon_key: 'nav_knowledge', match: ['/documents'] }),
    entry({ id: 'market', label: 'Marketplace', short_label: 'Marketplace', description: 'Discover agents, playbooks', href: '/marketplace', icon: 'store', icon_key: 'nav_marketplace', match: ['/marketplace'] }),
  ],
}

export const WORKSPACE: MenuSection = {
  id: 'workspace',
  label: 'WORKSPACE',
  module: null,
  entries: [
    entry({ id: 'team', label: 'Team Management', short_label: 'Team', description: 'Manage workspace members', href: '/team', icon: 'users', icon_key: 'nav_team', match: ['/team'] }),
    entry({ id: 'analytics', label: 'Analytics', short_label: 'Analytics', description: 'Performance, costs & insights', href: '/analytics', icon: 'trending-up', icon_key: 'nav_analytics', match: ['/analytics'] }),
    entry({ id: 'admin', label: 'Workspace Admin', short_label: 'Workspace Admin', description: 'Manage all workspaces', href: '/admin/workspaces', icon: 'building-2', icon_key: 'nav_admin_workspaces', match: ['/admin'] }),
  ],
}

export const FOOTER: readonly MenuEntry[] = [
  entry({ id: 'docs', label: 'Docs', short_label: 'Docs', description: null, href: 'https://docs.automatos.app', icon: 'book-open', icon_key: null, match: [], external: true }),
  entry({ id: 'settings', label: 'Settings', short_label: 'Settings', description: 'Profile, API keys, preferences', href: '/settings', icon: 'settings', icon_key: 'nav_settings', match: ['/settings'] }),
]

/** Core's whole menu: what an admin on the hosted edition is served. */
export const CORE_MENU: MenuDocument = {
  schema: 'automatos-menu/v1',
  sections: [OPERATIONS, WORKFORCE, WORKSPACE],
  footer: FOOTER,
}

/** A module's section (§9.4's example): one entry, a group of its own, an icon no map knows. */
export const MODULE_SECTION: MenuSection = {
  id: 'automatos.example',
  label: 'EXAMPLE',
  module: { id: 'automatos.example', name: 'Example', version: '0.1.0', read_only: false },
  entries: [
    entry({ id: 'automatos.example', label: 'Example', short_label: 'Example', description: 'A module', href: '/m/automatos/example', icon: 'example-orbit', icon_key: null, match: ['/m/automatos/example'] }),
  ],
}

/** The hrefs of core's eleven entries, in the served order. */
export const CORE_HREFS: readonly string[] = CORE_MENU.sections.flatMap((section) => section.entries.map((e) => e.href))

/** `menu` without the entries `ids` names, as core serves it to someone who may not see them. */
export function menuWithout(menu: MenuDocument, ids: readonly string[]): MenuDocument {
  const keep = (e: MenuEntry) => !ids.includes(e.id)
  return {
    ...menu,
    sections: menu.sections.map((section) => ({ ...section, entries: section.entries.filter(keep) })),
    footer: menu.footer.filter(keep),
  }
}

/** `menu` with a module's section after core's. */
export function menuWithModule(menu: MenuDocument, section: MenuSection = MODULE_SECTION): MenuDocument {
  return { ...menu, sections: [...menu.sections, section] }
}
