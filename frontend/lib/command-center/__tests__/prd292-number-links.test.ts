/**
 * PRD-292 §4.8 (US-206, D9) — where each number card opens, and who Analytics' links are for.
 */
import { describe, expect, it } from 'vitest'

import {
  ANALYTICS_HREF,
  MISSIONS_HREF,
  NUMBER_CARD_HREFS,
  analyticsHrefFor,
  errorsHref,
  isWorkspaceAdmin,
} from '@/lib/command-center/number-links'

describe('the number cards’ destinations', () => {
  it('open Summary, Board, Agent Management, Missions, Deliverables and Governance', () => {
    expect(NUMBER_CARD_HREFS).toEqual({
      needsYou: '/command-center',
      working: '/command-center/board',
      queue: '/command-center/board',
      agents: '/agents',
      missions: '/assignments?tab=missions',
      deliverables: '/deliverables',
      policyPlane: '/command-center/governance',
    })
    expect(MISSIONS_HREF).toBe('/assignments?tab=missions')
    expect(ANALYTICS_HREF).toBe('/analytics')
  })

  it('Errors opens Activity with failed items only, over the same period (the default left out)', () => {
    expect(errorsHref('1d')).toBe('/command-center/activity?status=failed')
    expect(errorsHref('7d')).toBe('/command-center/activity?status=failed&period=7d')
    expect(errorsHref('90d')).toBe('/command-center/activity?status=failed&period=90d')
  })
})

describe('Analytics is a link for workspace admins only', () => {
  it('owner, admin and the super-admin are workspace admins', () => {
    expect(isWorkspaceAdmin('owner', 'user')).toBe(true)
    expect(isWorkspaceAdmin('admin', null)).toBe(true)
    expect(isWorkspaceAdmin('viewer', 'super_admin')).toBe(true)
    expect(isWorkspaceAdmin(null, 'super_admin')).toBe(true)
  })

  it('editor, member, viewer and an unknown role are not', () => {
    expect(isWorkspaceAdmin('editor', 'user')).toBe(false)
    expect(isWorkspaceAdmin('member', 'admin')).toBe(false)
    expect(isWorkspaceAdmin('viewer', null)).toBe(false)
    expect(isWorkspaceAdmin(null, null)).toBe(false)
    expect(isWorkspaceAdmin(undefined, undefined)).toBe(false)
  })

  it('gives the Analytics address to an admin and no link to anyone else', () => {
    expect(analyticsHrefFor(true)).toBe('/analytics')
    expect(analyticsHrefFor(false)).toBeNull()
  })
})
