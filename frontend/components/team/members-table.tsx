'use client'

import { useState, type ReactNode } from 'react'
import { motion } from 'framer-motion'
import { RefreshCw } from 'lucide-react'
import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { ErrorState } from '@/components/shared/error-state'
import { MemberRow } from './member-row'
import { displayName } from './team-format'
import type { TeamMember } from './team-types'

interface MembersTableProps {
    members: TeamMember[]
    loading: boolean
    /** Set when the members did not load: said in place of the rows, with a way to ask again. */
    error?: string | null
    onRetry?: () => void
    onRoleChange: (memberId: number, newRole: string) => void
    /** Rejects when it was refused, after saying so. */
    onRemove: (memberId: number) => Promise<void>
    /** PRD-277 US-504: more buttons for a row (enterprise install admins); none otherwise. */
    renderActions?: (member: TeamMember) => ReactNode
}

/**
 * The members card: the column headings, then a loading line, that they did not load, the
 * "no members found" line, or one row per member (`members` is already filtered by the search box).
 * Remove asks first, by name (PRD-315 8.5).
 */
export function MembersTable({ members, loading, error, onRetry, onRoleChange, onRemove, renderActions }: MembersTableProps) {
    const [removing, setRemoving] = useState<TeamMember | null>(null)
    return (
        <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, delay: 0.2 }}
            className="glass-card rounded-xl border border-border/30 overflow-hidden"
        >
            <div className="p-4 pr-14 border-b border-border/30 bg-white/5 hidden md:grid grid-cols-12 gap-4 font-medium text-sm text-muted-foreground">
                <div className="col-span-4">User</div>
                <div className="col-span-2">Role</div>
                <div className="col-span-2">Last active</div>
                <div className="col-span-2">Activity · 30d</div>
                <div className="col-span-2">Joined</div>
            </div>

            {loading ? (
                <div className="p-12 text-center text-muted-foreground flex flex-col items-center gap-2">
                    <RefreshCw className="w-6 h-6 animate-spin opacity-50" />
                    Loading members...
                </div>
            ) : error ? (
                <ErrorState title="The members did not load" description={error} onRetry={onRetry} className="py-12" />
            ) : members.length === 0 ? (
                <div className="p-12 text-center text-muted-foreground">No members found using that search.</div>
            ) : (
                <div className="divide-y divide-white/5">
                    {members.map((member) => (
                        <MemberRow
                            key={member.id}
                            member={member}
                            onRoleChange={onRoleChange}
                            onRemove={() => setRemoving(member)}
                            actions={renderActions?.(member)}
                        />
                    ))}
                </div>
            )}

            {removing && (
                <DeleteConfirmation
                    open
                    onOpenChange={(next) => !next && setRemoving(null)}
                    title={`Remove ${displayName(removing)} from this workspace?`}
                    description={`${removing.email} loses access to this workspace at once. To come back, they have to be added again.`}
                    confirmLabel="Remove"
                    onConfirm={() => onRemove(removing.id)}
                />
            )}
        </motion.div>
    )
}
