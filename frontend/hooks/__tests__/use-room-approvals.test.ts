/**
 * Core Issue #1805 — room approval card reload hydration, PRD-289 non-asker privacy filtering,
 * stale-card reconciliation, and room-switch cleanup.
 */
import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, renderHook, waitFor } from '@testing-library/react'
import type { ApprovalGrant } from '@/lib/api-client'
import { approvalCardFromGrant } from '@/lib/chat/approvals'
import { cardsOfChat, useChatApprovalsStore } from '@/lib/chat-controller/approvals'

const listApprovalGrants = vi.hoisted(() => vi.fn())
vi.mock('@/lib/api-client', () => ({
  apiClient: { listApprovalGrants },
}))

import { roomApprovalScope, useRoomApprovals } from '../use-room-approvals'

function fullGrant(id: number, overrides: Partial<ApprovalGrant> = {}): ApprovalGrant {
  return {
    id,
    workspace_id: 'ws-1',
    subject_type: 'tool_call',
    subject_id: `sandbox_create:${id}`,
    tool_name: 'sandbox_create',
    risk_tier: 'internal_write',
    agent_id: 7,
    status: 'pending',
    kind: 'approval',
    reason: 'Confirmation required before running sandbox_create',
    question_md: 'Create python sandbox',
    estimated_cost_usd: null,
    requested_at: '2026-12-10T10:00:00Z',
    expires_at: '2099-01-01T00:00:00Z',
    granted_at: null,
    granted_by: null,
    revoked_at: null,
    revoked_by: null,
    oversight: {
      risk_class: 'internal_write',
      tier: 'human_in_the_loop',
      rationale: 'Requires human approval.',
      requires_approval: true,
    },
    details: {
      action: 'sandbox_create',
      params: { template: 'python' },
      action_description: 'Create an isolated sandbox',
      room_id: 'room-1',
    },
    ...overrides,
  }
}

/** A room card redacted by backend `as_the_caller_sees_them` (`SHOWN_TO_OTHERS`) for a non-asker. */
function redactedGrant(id: number): ApprovalGrant {
  return {
    id,
    tool_name: 'sandbox_create',
    status: 'pending',
    agent_id: 7,
    requested_at: '2026-12-10T10:00:00Z',
    expires_at: '2099-01-01T00:00:00Z',
    granted_at: null,
    revoked_at: null,
    answered_at: null,
  } as ApprovalGrant
}

afterEach(() => {
  vi.clearAllMocks()
  useChatApprovalsStore.setState({ filed: [] })
})

describe('approvalCardFromGrant', () => {
  it('converts an asker-visible pending tool_call grant into a tool approval card', () => {
    const card = approvalCardFromGrant(fullGrant(42))
    expect(card).toEqual({
      kind: 'tool',
      key: 'tool-42',
      data: {
        grant_id: 42,
        action: 'sandbox_create',
        message: 'Create an isolated sandbox',
        question_md: 'Create python sandbox',
        params: { template: 'python' },
        risk_tier: 'human_in_the_loop',
        risk_class: 'internal_write',
        oversight_rationale: 'Requires human approval.',
        requires_approval: true,
      },
    })
  })

  it('drops redacted non-asker grants, expired grants, and question grants', () => {
    expect(approvalCardFromGrant(redactedGrant(99))).toBeNull()
    expect(approvalCardFromGrant(fullGrant(43, { expires_at: '2020-01-01T00:00:00Z' }))).toBeNull()
    expect(approvalCardFromGrant(fullGrant(44, { kind: 'question' }))).toBeNull()
    expect(approvalCardFromGrant(fullGrant(45, { status: 'granted' }))).toBeNull()
  })
})

describe('useRoomApprovals', () => {
  it('hydrates pending asker cards on mount and ignores redacted non-asker grants', async () => {
    listApprovalGrants.mockResolvedValueOnce({
      grants: [fullGrant(11), redactedGrant(12)],
    })

    renderHook(() => useRoomApprovals('room-1', { enabled: true, sending: false }))

    await waitFor(() => {
      const cards = cardsOfChat(useChatApprovalsStore.getState().filed, roomApprovalScope('room-1'))
      expect(cards.map((c) => c.key)).toEqual(['tool-11'])
    })
    expect(listApprovalGrants).toHaveBeenCalledWith('pending', 'approval', 'room-1')
  })

  it('clears stale waiting cards resolved elsewhere while preserving answered cards', async () => {
    const scope = roomApprovalScope('room-1')
    const stale = approvalCardFromGrant(fullGrant(20))!
    const answered = approvalCardFromGrant(fullGrant(21))!
    useChatApprovalsStore.getState().file(scope, [stale, answered], 'r-1', new Date())
    useChatApprovalsStore.getState().setStatus(scope, answered.key, 'answered')
    listApprovalGrants.mockResolvedValueOnce({ grants: [fullGrant(22)] })

    renderHook(() => useRoomApprovals('room-1', { enabled: true, sending: false }))

    await waitFor(() => {
      const cards = cardsOfChat(useChatApprovalsStore.getState().filed, scope)
      expect(cards.map((c) => [c.key, c.status])).toEqual([
        ['tool-21', 'answered'],
        ['tool-22', 'waiting'],
      ])
    })
  })

  it('clears previous room cards when switching rooms and drops stale in-flight responses', async () => {
    let resolveRoom1!: (value: { grants: ApprovalGrant[] }) => void
    listApprovalGrants
      .mockImplementationOnce(
        () =>
          new Promise<{ grants: ApprovalGrant[] }>((resolve) => {
            resolveRoom1 = resolve
          }),
      )
      .mockResolvedValueOnce({ grants: [fullGrant(32, { details: { action: 'sandbox_exec', room_id: 'room-2' } })] })

    const scope1 = roomApprovalScope('room-1')
    useChatApprovalsStore.getState().file(scope1, [approvalCardFromGrant(fullGrant(30))!], 'r-1', new Date())

    const { rerender } = renderHook(
      ({ roomId }: { roomId: string }) => useRoomApprovals(roomId, { enabled: true, sending: false }),
      { initialProps: { roomId: 'room-1' } },
    )

    rerender({ roomId: 'room-2' })

    await waitFor(() => {
      expect(cardsOfChat(useChatApprovalsStore.getState().filed, scope1)).toEqual([])
      expect(cardsOfChat(useChatApprovalsStore.getState().filed, roomApprovalScope('room-2')).map((c) => c.key)).toEqual([
        'tool-32',
      ])
    })

    // A late response from room-1 must never repopulate room-1 after switching away.
    await act(async () => {
      resolveRoom1({ grants: [fullGrant(31)] })
      await Promise.resolve()
    })
    expect(cardsOfChat(useChatApprovalsStore.getState().filed, scope1)).toEqual([])
  })

  it('does not fetch when disabled and fails soft on request errors', async () => {
    renderHook(() => useRoomApprovals('room-1', { enabled: false, sending: false }))
    expect(listApprovalGrants).not.toHaveBeenCalled()

    listApprovalGrants.mockRejectedValueOnce(new Error('HTTP 403'))
    renderHook(() => useRoomApprovals('room-1', { enabled: true, sending: false }))
    await waitFor(() => expect(listApprovalGrants).toHaveBeenCalledTimes(1))
    expect(cardsOfChat(useChatApprovalsStore.getState().filed, roomApprovalScope('room-1'))).toEqual([])
  })
})
