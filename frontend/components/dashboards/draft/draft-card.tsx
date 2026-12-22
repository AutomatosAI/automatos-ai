'use client'

/**
 * PRD-300 §5.13 (US-213) — a dashboard Auto drafted in an ordinary chat, offered as a card under the reply, in the
 * family of the chat's other cards: "Dashboard draft", its title, that nothing is saved yet, and one action, "Open the
 * draft". The action puts the draft in Data's store with the chat it came from (so the next change continues that chat
 * and a save marks it as made by Auto) and opens it: on the new dashboard's page, or on its dashboard when it carries one.
 * A draft of an existing dashboard keeps the version it was drafted from, which saving it names (PRD-300 §5.13).
 *
 * Drawn only for a manager of the workspace, only while the install has dashboards on, and only while the current
 * workspace is the one the draft was made in (its stamp); otherwise nothing. A draft with no stamp is never drawn. The
 * draft is held for the workspace it was made in, never another. The card shows no figure: a draft holds none.
 */
import Link from 'next/link'
import { LayoutDashboard } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { BAR_BUTTON } from '@/components/dashboards/open/bar-button'
import { isWorkspaceManager } from '@/components/shared/page/manager-rule'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import { useDraftStore } from '@/lib/dashboards/draft-store'
import { DRAFT_BAND, DRAFT_CARD_LABEL, OPEN_THE_DRAFT } from '@/lib/dashboards/labels'
import type { ChatDashboardDraft } from '@/types'

import { draftHref } from './held-elsewhere'

export interface DashboardDraftCardProps {
  /** The draft, stamped with the workspace it was made in. */
  readonly draft: ChatDashboardDraft
  /** The conversation the draft came from. */
  readonly chatId: string
}

/** The version a draft of an existing dashboard was made from, as the store holds it; nothing for a new one. */
function baseOf(baseVersion: string | undefined): { baseVersion?: string } {
  return baseVersion === undefined ? {} : { baseVersion }
}

export function DashboardDraftCard({ draft, chatId }: DashboardDraftCardProps) {
  const workspace = useWorkspaceOptional()?.workspace
  const hold = useDraftStore((state) => state.hold)
  const { workspaceId: madeIn, base_version: baseVersion, ...plain } = draft
  if (workspace === undefined || workspace === null || workspace.dashboards !== true || !isWorkspaceManager(workspace.role)) {
    return null
  }
  if (madeIn === undefined || madeIn !== workspace.id) return null
  return (
    <div className="pl-11" data-testid="dashboard-draft-card">
      <div className="flex max-w-[92%] flex-wrap items-center gap-3 rounded-xl border border-border bg-card px-4 py-3">
        <LayoutDashboard aria-hidden className="h-4 w-4 flex-none text-muted-foreground" />
        <div className="min-w-0 flex-1">
          <p className="font-mono text-[10.5px] uppercase tracking-[0.08em] text-muted-foreground">{DRAFT_CARD_LABEL}</p>
          <p className="truncate font-serif text-[17px] font-medium">{draft.title}</p>
          <p className="text-[12.5px] text-muted-foreground">{DRAFT_BAND}</p>
        </div>
        <Button asChild size="sm" className={BAR_BUTTON}>
          <Link href={draftHref(draft.dashboard_id)} onClick={() => hold({ workspaceId: madeIn, draft: plain, chatId, ...baseOf(baseVersion) })}>
            {OPEN_THE_DRAFT}
          </Link>
        </Button>
      </div>
    </div>
  )
}
