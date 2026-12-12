'use client'

/**
 * PRD-300 §5.13 (US-213, US-214) — a draft is never dropped without a word. Data's store holds one draft for the
 * workspace, kept while the person moves between the app's pages. A screen that does not show the held draft (the
 * Dashboards page holding a change to a dashboard, or a dashboard holding a new draft or a change to another one) says
 * a draft that is not saved is waiting, with the way to it, so starting another does not replace it unseen.
 */
import Link from 'next/link'

import { Button } from '@/components/ui/button'
import { BAR_BUTTON } from '@/components/dashboards/open/bar-button'
import { useWorkspace } from '@/components/workspace-provider'
import { useHeldDraft } from '@/lib/dashboards/draft-store'
import { HELD_ELSEWHERE, OPEN_THE_DRAFT } from '@/lib/dashboards/labels'

import { NEW_DASHBOARD_HREF, dashboardHref } from '../page/hrefs'

/** Where a held draft is shown: the new dashboard's page for a new one, its dashboard for a change. */
export function draftHref(dashboardId: string | null): string {
  return dashboardId === null ? NEW_DASHBOARD_HREF : dashboardHref(dashboardId)
}

/** `here` is the dashboard this screen shows, or null for the Dashboards page. */
export function HeldElsewhere({ here }: { here: string | null }) {
  const held = useHeldDraft(useWorkspace().workspace?.id)
  if (held === null || held.draft.dashboard_id === here) return null
  return (
    <div role="status" className="flex flex-wrap items-center gap-3 rounded-[10px] border border-border bg-card px-3 py-2.5 text-[13px]" data-testid="held-elsewhere">
      <span className="min-w-0 flex-1">{HELD_ELSEWHERE}</span>
      <Button asChild size="sm" variant="outline" className={BAR_BUTTON}>
        <Link href={draftHref(held.draft.dashboard_id)}>{OPEN_THE_DRAFT}</Link>
      </Button>
    </div>
  )
}
