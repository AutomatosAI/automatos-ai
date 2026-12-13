'use client'

/**
 * PRD-300 (owner's decision of 13 Dec 2026) — the dashboard tile Auto drew under a reply (`platform_show_dashboard_tile`:
 * the reply's live `dashboardCard`, else its saved `dashboard_card@1` part, lib/chat/turn-parts.ts), lined up with the
 * message's bubble in Studio; a theme's ReplyExtras passes its own class. The card itself is
 * components/dashboards/chat-card/dashboard-tile-card.tsx: its figures, "Add to a dashboard", and the one-line notice
 * for anyone who is not an owner or admin, or while dashboards are off.
 */
import { DashboardTileCard } from '@/components/dashboards/chat-card/dashboard-tile-card'
import type { TurnDashboardCard } from '@/types'

/** The avatar's width and gap (w-8 + space-x-3), so the card lines up with the message's bubble. */
const ALIGNED_CLASS = 'max-w-[92%] space-y-2 pl-11'

export interface ThreadDashboardCardProps {
  readonly card: TurnDashboardCard
  readonly chatId: string
  /** When the reply was made; undefined while it is streamed. */
  readonly repliedAt?: string
  /** The wrapper's class: by default Studio's, lined up with the message's bubble (a theme's ReplyExtras passes its own). */
  readonly className?: string
}

export function ThreadDashboardCard({ card, chatId, repliedAt, className = ALIGNED_CLASS }: ThreadDashboardCardProps) {
  return (
    <div className={className} data-testid="thread-dashboard-card">
      <DashboardTileCard card={card} chatId={chatId} repliedAt={repliedAt} />
    </div>
  )
}
