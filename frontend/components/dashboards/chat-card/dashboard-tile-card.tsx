'use client'

/**
 * PRD-300 (owner's decision of 13 Dec 2026) — the one dashboard tile Auto drew under a reply, with its real figures,
 * drawn by the dashboards' own renderer (`DashboardSurface`, as a draft's tiles: a manager's, with no menu).
 *
 * - Its figures are read through the draft route (hooks/use-dashboard-card-figures.ts), when lib/dashboards/card-reads.ts
 *   says: when it comes into view, or, for a card that reads a connected app a day after the reply, on "Show the
 *   figures". Until then it says when they will be read.
 * - A refusal from the route (the document no longer passes its checks, an app was disconnected) is the server's
 *   sentence, with no "Add to a dashboard"; a read that failed otherwise offers to try again.
 * - "Add to a dashboard" (./add-to-dashboard.tsx) holds the tile as an unsaved change and opens the dashboard.
 * - Workspace owners and admins only, while the install has dashboards on, as dashboards are today; anyone else reads
 *   one line saying so, and nothing is asked of the server.
 */
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { LoadingState } from '@/components/shared/loading-state'
import { isWorkspaceManager } from '@/components/shared/page/manager-rule'
import { useWorkspaceOptional } from '@/components/workspace-provider'
import { useDashboardCardFigures } from '@/hooks/use-dashboard-card-figures'
import { whenCardReads, type CardRead } from '@/lib/dashboards/card-reads'
import {
  CHAT_CARD_LABEL,
  CHAT_CARD_NOTICE,
  FIGURES_ON_ASKING,
  FIGURES_WHEN_SHOWN,
  READING_THE_FIGURES,
  SHOW_THE_FIGURES,
  TRY_AGAIN,
} from '@/lib/dashboards/labels-chat-card'
import { isLastingRefusal } from '@/lib/dashboards/requests'
import { themeErrorMessage } from '@/lib/theme-host/api'
import type { TurnDashboardCard } from '@/types'

import { Said } from '../draft/draft-parts'
import { DRAFT_TILE } from '../draft/starting-point'
import { BAR_BUTTON } from '../open/bar-button'
import { DashboardSurface } from '../tiles/dashboard-surface'
import { AddToDashboard } from './add-to-dashboard'
import { useInView } from './use-in-view'

export interface DashboardTileCardProps {
  readonly card: TurnDashboardCard
  /** The conversation the card came from: a new dashboard made from it is marked as made by Auto. */
  readonly chatId: string
  /** When the reply was made (a saved message's `createdAt`); undefined while it is streamed. */
  readonly repliedAt?: string
}

const LINE = 'text-[12.5px] text-muted-foreground'

type Figures = ReturnType<typeof useDashboardCardFigures>

interface BodyProps {
  readonly figures: Figures
  readonly asked: boolean
  readonly reads: CardRead
  readonly onShow: () => void
}

function WaitingLine({ reads, onShow }: Pick<BodyProps, 'reads' | 'onShow'>) {
  if (reads === 'on_view') return <p className={LINE}>{FIGURES_WHEN_SHOWN}</p>
  return (
    <div className="flex flex-wrap items-center gap-3" data-testid="dashboard-card-waits">
      <p className={LINE}>{FIGURES_ON_ASKING}</p>
      <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} onClick={onShow}>
        {SHOW_THE_FIGURES}
      </Button>
    </div>
  )
}

function FailedRead({ figures }: { figures: Figures }) {
  return (
    <div className="flex flex-col items-start gap-2">
      <Said alert>{themeErrorMessage(figures.error)}</Said>
      {!isLastingRefusal(figures.error) && (
        <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} disabled={figures.isFetching}
          onClick={() => void figures.refetch()}>
          {TRY_AGAIN}
        </Button>
      )}
    </div>
  )
}

function CardBody({ figures, asked, reads, onShow }: BodyProps) {
  if (figures.data !== undefined) return <DashboardSurface messages={figures.data.messages} tile={DRAFT_TILE} />
  if (figures.isError) return <FailedRead figures={figures} />
  if (asked) return <LoadingState variant="spinner" label={READING_THE_FIGURES} />
  return <WaitingLine reads={reads} onShow={onShow} />
}

function ManagerCard({ card, chatId, repliedAt }: DashboardTileCardProps) {
  const [reads] = useState(() => whenCardReads(card.document, repliedAt, Date.now()))
  const [pressed, setPressed] = useState(false)
  const view = useInView<HTMLDivElement>()
  const asked = reads === 'on_view' ? view.seen : pressed
  const figures = useDashboardCardFigures(card.document, asked)
  const refused = figures.isError && isLastingRefusal(figures.error)
  return (
    <div ref={view.ref} className="flex flex-col gap-3 rounded-xl border border-border bg-card px-4 py-3"
      data-testid="dashboard-tile-card" data-reads={reads}>
      <div className="flex flex-wrap items-start gap-3">
        <div className="min-w-0 flex-1">
          <p className="font-mono text-[10.5px] uppercase tracking-[0.08em] text-muted-foreground">{CHAT_CARD_LABEL}</p>
          <p className="truncate font-serif text-[17px] font-medium">{card.title}</p>
        </div>
        {!refused && <AddToDashboard card={card} chatId={chatId} />}
      </div>
      <CardBody figures={figures} asked={asked} reads={reads} onShow={() => setPressed(true)} />
    </div>
  )
}

/** The tile for a manager while dashboards are on; the one-line notice for anyone else; nothing while that is not known. */
export function DashboardTileCard(props: DashboardTileCardProps) {
  const context = useWorkspaceOptional()
  const workspace = context?.workspace ?? null
  if (workspace === null && context?.isLoading === true) return null
  if (workspace === null || workspace.dashboards !== true || !isWorkspaceManager(workspace.role)) {
    return (
      <p className={LINE} data-testid="dashboard-card-notice">
        {CHAT_CARD_NOTICE}
      </p>
    )
  }
  return <ManagerCard {...props} />
}
