'use client'

import { useState } from 'react'
import { AlertCircle, Users, UserPlus, RefreshCw, X } from 'lucide-react'
import { isWithinDays } from '@/lib/format-relative'
import { InviteModal } from './invite-modal'
import { MembersTable } from './members-table'
import { PendingInvitations } from './pending-invitations'
import { ACTIVE_WITHIN_DAYS } from './team-format'
import { useTeamMembers } from './use-team-members'
import { useAuth } from '@/lib/auth-hooks'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { PageHeader, SearchInput } from '@/components/shared'
import { isEnterprise } from '@/lib/edition-name'
import { EnterpriseMemberActions } from './enterprise-member-actions'
import { EnterpriseGroups } from './enterprise-groups'
import { EnterpriseWaitingSection } from './enterprise-waiting-section'

/**
 * The Team page: header with member count, refresh and invite; the search box; pending
 * invitations; the member list; and the invite modal. Data and actions come from
 * `useTeamMembers` (use-team-members.ts).
 */
export function TeamManagement() {
    const { orgId } = useAuth()
    const [actionError, setActionError] = useState<string | null>(null)
    const {
        workspaceId,
        loading,
        members,
        pendingInvites,
        fetchMembers,
        handleRevokeInvite,
        handleRoleChange,
        handleRemoveMember,
        error,
        retry,
    } = useTeamMembers(setActionError)
    const [isInviteOpen, setIsInviteOpen] = useState(false)
    const [searchTerm, setSearchTerm] = useState('')
    // PRD-277 US-504: enterprise has no invitations (people sign in with the organisation's identity
    // provider); an install admin (the API's role) places people waiting and ends a person's access,
    // in components only enterprise renders, so no other edition runs their hooks.

    const filteredMembers = members.filter(m =>
        m.name?.toLowerCase().includes(searchTerm.toLowerCase()) ||
        m.email.toLowerCase().includes(searchTerm.toLowerCase())
    )

    // The API nulls the activity fields for roles without audit:view; render
    // "—" for those, never a misleading "0 tool runs" or "never".
    const canSeeActivity = members.some((m) => m.tool_runs_30d !== null)

    return (
        <div className="space-y-6">
            {/* Header */}
            <PageHeader
                title="Team"
                titleAccent="Management"
                eyebrow="Workspace · members"
                lede="Who has access to this workspace, what they can do, and who's pending an invite. Roles inherit from workspace to team to individual."
                actions={
                    <>
                        {/* PRD-315 3.6: a team always has someone in it, so "0 Members" is a read that is not in. */}
                        {!error && members.length > 0 && (
                            <Badge variant="outline" className="text-brand-primary border-brand-primary/30">
                                <Users className="w-3 h-3 mr-1" />
                                {members.length} Members
                                {canSeeActivity && (
                                    <span className="text-muted-foreground font-normal ml-1">
                                        · {members.filter((m) => isWithinDays(m.last_active_at, ACTIVE_WITHIN_DAYS)).length} active this week
                                    </span>
                                )}
                            </Badge>
                        )}

                        <Button
                            onClick={fetchMembers}
                            variant="outline"
                            size="sm"
                            disabled={loading}
                        >
                            <RefreshCw className={`w-4 h-4 mr-2 ${loading ? 'animate-spin' : ''}`} />
                            Refresh
                        </Button>

                        {!isEnterprise && (
                            <Button
                                onClick={() => setIsInviteOpen(true)}
                                disabled={!workspaceId || loading}
                                className="bg-brand-primary hover:bg-brand-primary/90"
                            >
                                <UserPlus className="w-4 h-4 mr-2" />
                                Invite Member
                            </Button>
                        )}
                    </>
                }
            />

            {/* Search Bar */}
            <SearchInput
                value={searchTerm}
                onChange={setSearchTerm}
                placeholder="Search members by name or email..."
            />

            {/* Inline action error banner */}
            {actionError && (
                <Alert
                    variant="destructive"
                    className="flex items-center justify-between gap-4 rounded-xl border-destructive/30 bg-destructive/10 px-4 py-3 text-destructive"
                >
                    <div className="flex items-center gap-3 min-w-0">
                        <AlertCircle className="w-5 h-5 shrink-0" aria-hidden="true" />
                        <AlertDescription className="text-sm text-destructive">{actionError}</AlertDescription>
                    </div>
                    <Button
                        type="button"
                        variant="ghost"
                        size="icon"
                        onClick={() => setActionError(null)}
                        aria-label="Dismiss alert"
                        className="h-8 w-8 shrink-0 text-destructive/80 hover:text-destructive hover:bg-destructive/15"
                    >
                        <X className="w-4 h-4" aria-hidden="true" />
                    </Button>
                </Alert>
            )}

            {/* Pending invitations */}
            {!isEnterprise && pendingInvites.length > 0 && (
                <PendingInvitations pendingInvites={pendingInvites} onRevoke={handleRevokeInvite} />
            )}

            {isEnterprise && (
                <EnterpriseWaitingSection workspaceId={workspaceId} onPlaced={fetchMembers} onError={setActionError} />
            )}

            {/* Members List */}
            <MembersTable
                members={filteredMembers}
                loading={loading}
                error={error}
                onRetry={retry}
                onRoleChange={handleRoleChange}
                onRemove={handleRemoveMember}
                renderActions={
                    isEnterprise
                        ? (member) => (
                              <EnterpriseMemberActions
                                  member={member}
                                  onChanged={fetchMembers}
                                  onError={setActionError}
                              />
                          )
                        : undefined
                }
            />

            {isEnterprise && <EnterpriseGroups workspaceId={workspaceId} />}

            {!isEnterprise && (
                <InviteModal
                    isOpen={isInviteOpen}
                    onClose={() => setIsInviteOpen(false)}
                    onInvite={() => fetchMembers()}
                    workspaceId={workspaceId}
                />
            )}
        </div>
    )
}
