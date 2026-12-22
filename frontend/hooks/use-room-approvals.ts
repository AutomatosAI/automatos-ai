'use client'

/**
 * Issue #1805 — hydrate open pending approval cards for the active room on mount, room switch,
 * and message settlement, and clear stale room cards when leaving the room.
 *
 * Respects PRD-289 room card privacy: the backend filters `GET /api/v1/approval-grants?room_id=`
 * through `as_the_caller_sees_them`, redacting non-asker grants to `SHOWN_TO_OTHERS`, and
 * `approvalCardFromGrant` drops redacted/expired grants so only the asker sees actionable cards.
 */
import { useEffect, useRef } from 'react'
import { apiClient } from '@/lib/api-client'
import { approvalCardFromGrant, type ApprovalCard } from '@/lib/chat/approvals'
import { useChatApprovalsStore } from '@/lib/chat-controller/approvals'

export interface UseRoomApprovalsOptions {
  /** Fetch only when the room is open and the caller can post & run agents/approvals. */
  readonly enabled: boolean
  /** While a live turn is streaming, file without pruning in-flight SSE cards. */
  readonly sending: boolean
  /** Changes when messages settle so pending cards stay reconciled with server state. */
  readonly refreshToken?: string | number
}

export function roomApprovalScope(roomId: string): string {
  return `room:${roomId}`
}

export function useRoomApprovals(
  roomId: string,
  { enabled, sending, refreshToken }: UseRoomApprovalsOptions,
): void {
  const scope = roomApprovalScope(roomId)
  const sendingRef = useRef(sending)
  sendingRef.current = sending

  // Clear answered & stale waiting tool cards whenever leaving or switching rooms.
  useEffect(() => () => {
    useChatApprovalsStore.getState().clearRoom(scope)
  }, [scope])

  useEffect(() => {
    if (!enabled) return
    let cancelled = false
    const hydrate = async () => {
      try {
        const response = await apiClient.listApprovalGrants('pending', 'approval', roomId)
        if (cancelled) return
        const grants = Array.isArray(response?.grants) ? response.grants : []
        const now = Date.now()
        const cards = grants
          .map((grant) => approvalCardFromGrant(grant, now))
          .filter((card): card is ApprovalCard => card !== null)
        const store = useChatApprovalsStore.getState()
        const replyId = `room-hydrate:${roomId}`
        if (sendingRef.current) {
          if (cards.length > 0) store.file(scope, cards, replyId, new Date(now))
        } else {
          store.reconcile(scope, cards, replyId, new Date(now))
        }
      } catch {
        // Fail-soft: viewers, members without approval-list access, or transient errors never break the room view.
      }
    }
    void hydrate()
    return () => {
      cancelled = true
    }
  }, [enabled, refreshToken, roomId, scope])
}
