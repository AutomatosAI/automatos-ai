/**
 * PRD-292 §4.8 (US-206, D9) — where each of the Command Center's number cards opens: the list behind its number.
 * A card with no list of its own (activation, SLOs, widget, primitives, retrieval, commerce) has no entry here and is
 * not drawn as a link. Section links are built by Wave 1's address helpers (sections.ts).
 */
import { ROSTER_HREF } from '@/lib/agents/agent-address'
import { DELIVERABLES_HREF } from '@/lib/ticket-links'

import { DEFAULT_PERIOD, PERIOD_PARAM, type CommandCenterPeriod } from './period'
import { commandCenterHref, sectionHref } from './sections'

/** Assignments, on its Missions tab (the tab the address names, `assignments-hub.tsx`). */
export const MISSIONS_HREF = '/assignments?tab=missions'
/** The Analytics page, where the spend and cache numbers are broken down. */
export const ANALYTICS_HREF = '/analytics'

/** The parameter Activity filters its stream by, and the value that keeps only what failed. */
export const ACTIVITY_STATUS_PARAM = 'status'
export const FAILED_STATUS = 'failed'

/** The cards whose destination does not depend on who is looking or on the period. */
export const NUMBER_CARD_HREFS = Object.freeze({
  /** Summary, where the Needs you list is. */
  needsYou: sectionHref('summary'),
  working: sectionHref('board'),
  queue: sectionHref('board'),
  agents: ROSTER_HREF,
  missions: MISSIONS_HREF,
  deliverables: DELIVERABLES_HREF,
  /** Governance, where the policy plane is switched on and read. */
  policyPlane: sectionHref('governance'),
})

/**
 * Activity with failed items only, over the same period as the Errors number (the default period is left out of the
 * address, as everywhere).
 */
export function errorsHref(period: CommandCenterPeriod): string {
  return commandCenterHref('activity', {
    [ACTIVITY_STATUS_PARAM]: FAILED_STATUS,
    [PERIOD_PARAM]: period === DEFAULT_PERIOD ? null : period,
  })
}

/** The workspace roles that administer a workspace (the server's workspace-admin tier: owner, admin). */
const WORKSPACE_ADMIN_ROLES: readonly string[] = ['owner', 'admin']
const SUPER_ADMIN = 'super_admin'

/** Whether the person administers this workspace, or is the install's super-admin: who Analytics' links are for. */
export function isWorkspaceAdmin(workspaceRole: string | null | undefined, systemRole: string | null | undefined): boolean {
  if (systemRole === SUPER_ADMIN) return true
  return workspaceRole != null && WORKSPACE_ADMIN_ROLES.includes(workspaceRole)
}

/** Analytics for a workspace admin; no link for anyone else. */
export function analyticsHrefFor(admin: boolean): string | null {
  return admin ? ANALYTICS_HREF : null
}
