'use client'

/**
 * PRD-289 Wave 1 (US-108) — the open room: its header, its messages (saved, then the person's own message being sent
 * and each agent's reply being written; lib/rooms/pending.ts), and the composer, which a room viewer does not get.
 * What the person may do comes from their workspace role and their room role (lib/rooms/permissions.ts); on the
 * local edition no person is ever offered (D10).
 */
import { useCallback, useEffect, useMemo } from 'react'
import { Hash } from 'lucide-react'
import { EmptyState, ErrorState, LoadingState } from '@/components/shared'
import { Button } from '@/components/ui/button'
import { useOpenRoom } from '@/hooks/use-open-room'
import { useProfile } from '@/hooks/use-profile'
import { isLocal } from '@/lib/auth-edition'
import { cardsOfChat, useChatApprovalsStore } from '@/lib/chat-controller/approvals'
import { isGone, roomErrorMessage } from '@/lib/rooms/errors'
import { mentionableMembers } from '@/lib/rooms/members'
import { toMessageViews } from '@/lib/rooms/message-view'
import { withPending } from '@/lib/rooms/pending'
import { roomAbilities } from '@/lib/rooms/permissions'
import type { MentionRef } from '@/lib/rooms/types'
import { RoomComposer } from './room-composer'
import { RoomHeader } from './room-header'
import { RoomMessageList } from './room-message-list'

export const ROOM_FAILED = 'The room could not be loaded.'
export const ROOM_GONE_TITLE = 'This room is no longer available'
export const ROOM_GONE_TEXT = 'It was deleted, or you are no longer in it.'
export const READ_ONLY = 'You can read this room. Its owner can make you a member so you can write in it.'
const YOU = 'You'

export interface RoomViewProps {
  readonly roomId: string
  readonly workspaceId: string | null
  readonly workspaceRole: string | null
  readonly onBack: () => void
  readonly onGone: () => void
}

export function RoomView({ roomId, workspaceId, workspaceRole, onBack, onGone }: RoomViewProps) {
  const { detail, messages, send, changed } = useOpenRoom(roomId)
  const profile = useProfile().data
  const me = profile?.id ?? null
  const myName = profile?.name || profile?.email || YOU
  const room = detail.data
  const members = useMemo(() => mentionableMembers(room?.members ?? []), [room?.members])
  const self = useMemo<MentionRef | null>(() => (me === null ? null : { type: 'user', id: me }), [me])
  const views = useMemo(
    () => toMessageViews(withPending({ saved: messages.messages, own: send.own, turns: send.turns, me, myName }), me),
    [messages.messages, send.own, send.turns, me, myName],
  )
  const approvalScope = `room:${roomId}`
  const filedApprovals = useChatApprovalsStore((state) => state.filed)
  const setApprovalStatus = useChatApprovalsStore((state) => state.setStatus)
  const openApprovals = useMemo(
    () => cardsOfChat(filedApprovals, approvalScope).filter((card) => card.status !== 'closed'),
    [filedApprovals, approvalScope],
  )
  // On room leave, close already-answered cards so remounting the room never resurrects live Approve/Deny buttons.
  useEffect(() => () => {
    const store = useChatApprovalsStore.getState()
    for (const card of cardsOfChat(store.filed, approvalScope)) {
      if (card.status === 'answered') store.setStatus(approvalScope, card.key, 'closed')
    }
  }, [approvalScope])
  const { reloadLatest } = messages
  const handleApprovalDecided = useCallback((key: string) => {
    setApprovalStatus(approvalScope, key, 'answered')
    void reloadLatest()
  }, [reloadLatest, approvalScope, setApprovalStatus])
  const handleApprovalClosed = useCallback((key: string) => {
    setApprovalStatus(approvalScope, key, 'closed')
  }, [approvalScope, setApprovalStatus])

  if (detail.isInitialLoading) return <LoadingState variant="page" label="Opening the room" />
  if (detail.error || !room) {
    if (isGone(detail.error)) {
      return <EmptyState icon={Hash} title={ROOM_GONE_TITLE} description={ROOM_GONE_TEXT} action={<Button variant="outline" onClick={onGone}>Back to the rooms</Button>} />
    }
    return <ErrorState title="The room failed to load" description={roomErrorMessage(detail.error, ROOM_FAILED)} onRetry={() => void detail.refetch()} />
  }

  const abilities = roomAbilities({ workspaceRole, myRole: room.myRole, onePerson: isLocal })
  const answering = room.turnInFlight === true && !send.sending
  return (
    <section className="flex h-full min-h-0 min-w-0 flex-col" aria-label={room.title}>
      <RoomHeader room={room} abilities={abilities} me={me} workspaceId={workspaceId} onBack={onBack} onChanged={changed} onGone={onGone} />
      {!messages.loaded && messages.error && (
        <ErrorState title="Messages failed to load" description={messages.error} onRetry={() => void messages.reloadLatest()} />
      )}
      {!messages.loaded && !messages.error && (
        <LoadingState variant="list" count={4} label="Loading the messages" className="flex-1 p-4" />
      )}
      {messages.loaded && (
        <RoomMessageList
          views={views}
          hasMore={messages.hasMore}
          loadingEarlier={messages.loadingEarlier}
          onLoadEarlier={() => void messages.loadEarlier()}
          answering={answering}
          approvals={openApprovals}
          onApprovalDecided={handleApprovalDecided}
          onApprovalClosed={handleApprovalClosed}
        />
      )}
      {messages.loaded && messages.error && <p role="alert" className="px-4 pb-1 text-xs text-destructive">{messages.error}</p>}
      {abilities.canPost ? (
        <RoomComposer
          members={members}
          allowAgents={abilities.canMentionAgents}
          self={self}
          sending={send.sending}
          canStop={send.canStop}
          onSend={send.send}
          onStop={send.stop}
        />
      ) : (
        <p className="border-t border-border p-3 text-sm text-muted-foreground">{READ_ONLY}</p>
      )}
    </section>
  )
}
