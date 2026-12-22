'use client'

/**
 * PRD-289 Wave 1 (US-108) — the open room's messages, oldest first. "Load earlier" asks the page before the oldest one
 * held (`before`). The list follows the newest message as it lands or as a reply is written, while the reader is at
 * the bottom (or has just written it); it stays put while they read further up, and while older pages are added above.
 * When another person's mention has an agent answering (`turnInFlight`), a line says so. An ask between agents and its
 * answer (PRD-289 Wave 2, D14) are each one line in their place (room-ask-line.tsx); every other message is drawn whole.
 */
import { useEffect, useRef } from 'react'
import { Loader2, MessagesSquare } from 'lucide-react'
import { EmptyState } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { MissionApprovalWidget } from '@/components/widgets/MissionApprovalWidget'
import { ToolApprovalWidget } from '@/components/widgets/ToolApprovalWidget'
import { MISSION_APPROVAL_TITLE, sourceName, TOOL_APPROVAL_TITLE, type FiledApproval } from '@/lib/chat/approvals'
import type { RoomMessageView } from '@/lib/rooms/message-view'
import { RoomAskLine } from './room-ask-line'
import { RoomMessageItem, type RoomInterviews } from './room-message'

export const LOAD_EARLIER = 'Load earlier messages'
export const AGENT_ANSWERING = 'An agent is answering…'
export const NO_MESSAGES_TITLE = 'No messages yet'
export const NO_MESSAGES_TEXT = 'Say hello. Type @ to bring in a member or an agent.'
/** How near the bottom (px) still counts as reading the newest messages. */
const FOLLOW_SLACK_PX = 80

export interface RoomMessageListProps {
  readonly views: readonly RoomMessageView[]
  readonly hasMore: boolean
  readonly loadingEarlier: boolean
  readonly onLoadEarlier: () => void
  /** Someone else's mention has an agent answering. */
  readonly answering: boolean
  /** Open tool / mission approval cards raised in this room during this session. */
  readonly approvals?: readonly FiledApproval[]
  readonly onApprovalDecided?: (key: string) => void
  readonly onApprovalClosed?: (key: string) => void
  readonly canPost?: boolean
  /** PRD-306: how the room's interview cards are answered. */
  readonly interviews?: RoomInterviews
  readonly onReply?: (view: RoomMessageView) => void
}

/** What changes when the bottom of the list changes: the newest message, its length, and open approval count. */
function newestMark(views: readonly RoomMessageView[], approvalCount: number): string {
  const newest = views[views.length - 1]
  return newest
    ? `${newest.id}:${newest.text.length}:${newest.reasoning.length}:${newest.narration.length}:${approvalCount}`
    : `${approvalCount}`
}

function nearBottom(box: HTMLElement): boolean {
  return box.scrollHeight - box.scrollTop - box.clientHeight <= FOLLOW_SLACK_PX
}

function RoomApprovalCard({
  card,
  onDecided,
  onClose,
}: {
  card: FiledApproval
  onDecided?: (key: string) => void
  onClose?: (key: string) => void
}) {
  const metadata = {
    source: { type: 'tool' as const, name: sourceName(card) },
    createdAt: card.filedAt,
  }
  if (card.kind === 'mission') {
    return (
      <MissionApprovalWidget
        id={card.key}
        title={MISSION_APPROVAL_TITLE}
        data={card.data}
        metadata={metadata}
        onClose={() => onClose?.(card.key)}
      />
    )
  }
  return (
    <ToolApprovalWidget
      id={card.key}
      title={TOOL_APPROVAL_TITLE}
      data={card.data}
      metadata={metadata}
      onDecided={() => onDecided?.(card.key)}
      onClose={() => onClose?.(card.key)}
    />
  )
}

export function RoomMessageList({
  views,
  hasMore,
  loadingEarlier,
  onLoadEarlier,
  answering,
  approvals = [],
  onApprovalDecided,
  onApprovalClosed,
  canPost = false,
  interviews,
  onReply,
}: RoomMessageListProps) {
  const bottom = useRef<HTMLDivElement>(null)
  const following = useRef(true)
  const mark = newestMark(views, approvals.length)
  const mineNewest = views[views.length - 1]?.mine === true

  useEffect(() => {
    if (mark && (following.current || mineNewest)) bottom.current?.scrollIntoView?.({ block: 'end' })
  }, [mark, mineNewest])

  return (
    <div
      className="min-h-0 flex-1 overflow-y-auto px-2 py-3 md:px-4"
      aria-live="polite"
      aria-relevant="additions"
      onScroll={(event) => {
        following.current = nearBottom(event.currentTarget)
      }}
    >
      {hasMore && (
        <div className="flex justify-center pb-2">
          <Button variant="ghost" size="sm" onClick={onLoadEarlier} disabled={loadingEarlier}>
            {loadingEarlier && <Loader2 aria-hidden className="mr-2 h-3.5 w-3.5 animate-spin" />}
            {LOAD_EARLIER}
          </Button>
        </div>
      )}
      {views.length === 0 ? (
        <EmptyState icon={MessagesSquare} title={NO_MESSAGES_TITLE} description={NO_MESSAGES_TEXT} />
      ) : (
        <ol className="space-y-1" aria-label="Messages">
          {views.map((view) => (
            view.line
              ? <RoomAskLine key={view.id} view={view} interviews={interviews} />
              : <RoomMessageItem key={view.id} view={view} interviews={interviews} canPost={canPost} onReply={onReply} />
          ))}
        </ol>
      )}
      {approvals.length > 0 && (
        <div className="mt-3 space-y-2 px-2 pl-11" data-testid="room-approvals">
          {approvals.map((card) => (
            <RoomApprovalCard
              key={card.key}
              card={card}
              onDecided={onApprovalDecided}
              onClose={onApprovalClosed}
            />
          ))}
        </div>
      )}
      {answering && (
        <p className="flex items-center gap-2 px-2 pt-2 text-xs text-muted-foreground" role="status">
          <Loader2 aria-hidden className="h-3.5 w-3.5 animate-spin" />
          {AGENT_ANSWERING}
        </p>
      )}
      <div ref={bottom} />
    </div>
  )
}
