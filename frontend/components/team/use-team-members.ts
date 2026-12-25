'use client'

/**
 * The team page's data: the current workspace's members and pending invitations, and the
 * actions on them (revoke an invitation, change a role, remove a member). Each action reloads
 * both lists when it succeeds, and says so when it was refused.
 */
import { useState, useEffect } from 'react'
import { toast } from 'sonner'
import { apiClient } from '@/lib/api-client'
import { isEnterprise } from '@/lib/auth-edition'
import { themeErrorMessage, useStepUp } from '@/lib/theme-host/api'
import { useWorkspace } from '@/hooks/use-workspace'
import type { PendingInvitation, TeamMember } from './team-types'

/**
 * PRD-261 A-07f (#1157): a role change needs, in SaaS, a sign-in from the last few minutes
 * (orchestrator/api/team.py `STEP_UP`). Called through `useStepUp`, so a refusal opens Clerk's
 * "confirm it's you" and the change is sent once more; the local edition sends it as is.
 */
function patchMemberRole(workspaceId: string, memberId: number, role: string) {
    return apiClient.patch(`/api/workspaces/${workspaceId}/team/members/${memberId}/role`, { role })
}

/** PRD-315 3.6: what the members card says when they did not load, beside Try again. */
export const MEMBERS_FAILED = 'Nothing was changed. Try again in a moment.'

/** Members and pending invitations, loaded whenever the workspace id changes. */
function useTeamRoster(workspaceId: string | null) {
    const [members, setMembers] = useState<TeamMember[]>([])
    const [pendingInvites, setPendingInvites] = useState<PendingInvitation[]>([])
    const [loadingMembers, setLoadingMembers] = useState(false)
    const [error, setError] = useState<string | null>(null)

    const fetchMembers = async () => {
        if (!workspaceId) return
        try {
            setLoadingMembers(true)
            const [membersRes, invitesRes] = await Promise.all([
                apiClient.request<TeamMember[]>(`/api/workspaces/${workspaceId}/team/members`),
                !isEnterprise
                    ? apiClient.request<PendingInvitation[]>(`/api/workspaces/${workspaceId}/team/invitations`).catch(() => [])
                    : Promise.resolve<PendingInvitation[]>([]),
            ])
            setMembers(membersRes)
            setPendingInvites(invitesRes)
            setError(null)
        } catch (err) {
            console.error("Failed to fetch members:", err)
            setError(MEMBERS_FAILED)
        } finally {
            setLoadingMembers(false)
        }
    }

    useEffect(() => {
        if (workspaceId) {
            fetchMembers()
        }
    }, [workspaceId])

    return { members, pendingInvites, loadingMembers, error, fetchMembers }
}

async function deleteTeamResource(
    path: string,
    failureLog: string,
    toastTitle: string,
    fetchMembers: () => Promise<void>,
    onActionError?: (message: string | null) => void,
) {
    onActionError?.(null)
    try {
        await apiClient.request(path, { method: 'DELETE' })
        fetchMembers()
    } catch (err) {
        console.error(failureLog, err)
        const message = themeErrorMessage(err)
        toast.error(toastTitle, { description: message })
        onActionError?.(message)
        throw err
    }
}

/**
 * Revoke, role change and remove; each reloads the roster. Revoke and remove are asked about where their buttons are
 * (PRD-315 8.5), and reject when they were refused, after saying so, so the question can stay open.
 */
function useMemberActions(
    workspaceId: string | null,
    fetchMembers: () => Promise<void>,
    onActionError?: (message: string | null) => void,
) {
    const changeRole = useStepUp(patchMemberRole)

    const handleRevokeInvite = async (invitationId: number) => {
        if (!workspaceId?.trim()) return
        await deleteTeamResource(
            `/api/workspaces/${workspaceId}/team/invitations/${invitationId}`,
            "Failed to revoke invitation:",
            'The invitation was not revoked',
            fetchMembers,
            onActionError,
        )
    }

    const handleRoleChange = async (memberId: number, newRole: string) => {
        if (!workspaceId?.trim()) return
        onActionError?.(null)
        try {
            await changeRole(workspaceId, memberId, newRole)
            fetchMembers()
        } catch (err) {
            console.error("Failed to update role:", err)
            // The server's sentence, the closed confirmation, or "couldn't confirm it's you".
            const message = themeErrorMessage(err)
            toast.error(message)
            onActionError?.(message)
        }
    }

    const handleRemoveMember = async (memberId: number) => {
        if (!workspaceId?.trim()) return
        await deleteTeamResource(
            `/api/workspaces/${workspaceId}/team/members/${memberId}`,
            "Failed to remove member:",
            'The member was not removed',
            fetchMembers,
            onActionError,
        )
    }

    return { handleRevokeInvite, handleRoleChange, handleRemoveMember }
}

/**
 * The current workspace's roster and the actions on it. `loading` is true while either the
 * workspace or the roster is still loading. `error` says the members did not load, and `retry`
 * asks for them again: for the page when it is the workspace itself that was not read.
 */
export function useTeamMembers(onActionError?: (message: string | null) => void) {
    const { workspaceId, loading: workspaceLoading, error: workspaceError } = useWorkspace()
    const roster = useTeamRoster(workspaceId)
    const actions = useMemberActions(workspaceId, roster.fetchMembers, onActionError)

    // Combined loading state
    const loading = workspaceLoading || roster.loadingMembers

    const error = !workspaceId && workspaceError ? MEMBERS_FAILED : roster.error
    const retry = workspaceId ? roster.fetchMembers : () => window.location.reload()

    return { workspaceId, loading, ...roster, ...actions, error, retry }
}
