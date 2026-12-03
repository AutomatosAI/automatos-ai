'use client'

/**
 * PRD-290 §4.8 — the Roster head's two actions in each style: Refresh, and New agent, a link to the New agent
 * form (it no longer opens a popup), in the primary style as the Roster-Grid frame draws it. A viewer gets
 * New agent disabled, with the reason, as before.
 */
import Link from 'next/link'
import { Plus, RefreshCw } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { NEW_AGENT_HREF } from '@/lib/agents/agent-address'
import { NEW_AGENT, REFRESH, VIEWER_CANNOT_CREATE } from './roster-copy'

const STUDIO_ICON = { width: 12, height: 12 } as const

export interface RosterHeadActionsProps {
  readonly canEdit: boolean
  readonly refreshing: boolean
  readonly refreshDisabled: boolean
  readonly onRefresh: () => void
}

export function StudioRosterActions({ canEdit, refreshing, refreshDisabled, onRefresh }: RosterHeadActionsProps) {
  return (
    <div className="cc-actions">
      <button type="button" className="cc-btn" onClick={onRefresh} disabled={refreshDisabled}>
        <RefreshCw style={STUDIO_ICON} className={refreshing ? 'animate-spin' : undefined} aria-hidden="true" />
        {REFRESH}
      </button>
      {canEdit ? (
        <Link href={NEW_AGENT_HREF} className="cc-btn primary">
          <Plus style={STUDIO_ICON} aria-hidden="true" />
          {NEW_AGENT}
        </Link>
      ) : (
        <button type="button" className="cc-btn primary" disabled title={VIEWER_CANNOT_CREATE}>
          <Plus style={STUDIO_ICON} aria-hidden="true" />
          {NEW_AGENT}
        </button>
      )}
    </div>
  )
}

export function ClassicRosterActions({ canEdit, refreshing, refreshDisabled, onRefresh }: RosterHeadActionsProps) {
  return (
    <>
      <Button onClick={onRefresh} variant="outline" size="sm" disabled={refreshDisabled}>
        <RefreshCw className={`mr-2 h-4 w-4 ${refreshing ? 'animate-spin' : ''}`} aria-hidden="true" />
        {REFRESH}
      </Button>
      {canEdit ? (
        <Button asChild>
          <Link href={NEW_AGENT_HREF}>
            <Plus className="mr-2 h-4 w-4" aria-hidden="true" />
            {NEW_AGENT}
          </Link>
        </Button>
      ) : (
        <Button disabled title={VIEWER_CANNOT_CREATE}>
          <Plus className="mr-2 h-4 w-4" aria-hidden="true" />
          {NEW_AGENT}
        </Button>
      )}
    </>
  )
}
