/**
 * PRD-316 §4 — the changes on a ticket and a person's approval keys, as React Query reads and writes them.
 *
 * A change moves when the Executor reports, so a list holding one that has not ended is read again every few
 * seconds. Where an Executor is connected, a quiet ticket is read again too, less often: an agent may ask for a
 * change on it, and a result may still arrive for one that was taken back late. Signing or declining also answers
 * the approval card, so both refresh the approvals. Adding and removing a key goes through `useStepUp`: the server
 * asks for a sign-in from the last few minutes.
 */
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'

import { useWorkspaceOptional } from '@/components/workspace-provider'
import { approvalGrantsQueryKeys } from '@/hooks/use-approval-grants'
import {
  addApproverKey, askForChange, declineChange, getChange, getChangeOptions, listApproverKeys, listTicketChanges,
  removeApproverKey, signChange,
} from '@/lib/api/changes'
import type { ApproverKeys, ChangeDetail, ChangeOptions, ChangeState, ChangeSummary, SignedApproval } from '@/lib/api/changes'
import { useStepUp } from '@/lib/theme-host/api'

const LIVE_POLL_MS = 10_000
const QUIET_POLL_MS = 60_000
const OPTIONS_FRESH_MS = 60_000
const ENDED: readonly ChangeState[] = ['verified', 'rolled_back', 'rollback_blocked', 'refused', 'declined', 'expired']

export const changesQueryKeys = {
  all: ['changes'] as const,
  ticket: (workspaceId: string | null, taskId: number) => ['changes', workspaceId, 'ticket', taskId] as const,
  one: (workspaceId: string | null, changeId: string) => ['changes', workspaceId, 'one', changeId] as const,
  options: (workspaceId: string | null) => ['changes', workspaceId, 'options'] as const,
  keys: (workspaceId: string | null) => ['changes', workspaceId, 'approver-keys'] as const,
}

/** Whether nothing will move this change any more. */
export const hasEnded = (state: ChangeState): boolean => ENDED.includes(state)

const useWorkspaceId = (): string | null => useWorkspaceOptional()?.workspace?.id ?? null

/** A ticket's changes, newest first. `connected`: this workspace has an Executor. */
export function useTicketChanges(taskId: number, connected: boolean) {
  return useQuery<readonly ChangeSummary[]>({
    queryKey: changesQueryKeys.ticket(useWorkspaceId(), taskId),
    queryFn: () => listTicketChanges(taskId),
    enabled: Number.isInteger(taskId),
    refetchInterval: (changes) => {
      if (changes?.some((change) => !hasEnded(change.state))) return LIVE_POLL_MS
      return connected ? QUIET_POLL_MS : false
    },
  })
}

/** One change with the exact document, and what this person needs to sign it. */
export function useChange(changeId: string) {
  return useQuery<ChangeDetail>({
    queryKey: changesQueryKeys.one(useWorkspaceId(), changeId),
    queryFn: () => getChange(changeId),
    refetchInterval: (change) => (change && hasEnded(change.state) ? false : LIVE_POLL_MS),
  })
}

/** What can be asked for here; no Executors when none is connected. */
export function useChangeOptions() {
  return useQuery<ChangeOptions>({
    queryKey: changesQueryKeys.options(useWorkspaceId()),
    queryFn: getChangeOptions,
    staleTime: OPTIONS_FRESH_MS,
  })
}

function useRefreshChanges() {
  const queryClient = useQueryClient()
  return () => Promise.all([
    queryClient.invalidateQueries({ queryKey: changesQueryKeys.all }),
    queryClient.invalidateQueries({ queryKey: approvalGrantsQueryKeys.all }),
  ])
}

export function useAskForChange() {
  return useMutation({ mutationFn: askForChange, onSuccess: useRefreshChanges() })
}

/** Both answers read the change again when refused too: a refusal usually means that it has moved. */
export function useSignChange(changeId: string) {
  return useMutation({
    mutationFn: (approval: SignedApproval) => signChange(changeId, approval), onSettled: useRefreshChanges(),
  })
}

export function useDeclineChange(changeId: string) {
  return useMutation({ mutationFn: () => declineChange(changeId), onSettled: useRefreshChanges() })
}

/** This person's own approval keys, and the Executors connected here. */
export function useApproverKeys() {
  return useQuery<ApproverKeys>({ queryKey: changesQueryKeys.keys(useWorkspaceId()), queryFn: listApproverKeys })
}

export function useAddApproverKey() {
  return useMutation({ mutationFn: useStepUp(addApproverKey), onSuccess: useRefreshChanges() })
}

export function useRemoveApproverKey() {
  return useMutation({ mutationFn: useStepUp(removeApproverKey), onSuccess: useRefreshChanges() })
}
