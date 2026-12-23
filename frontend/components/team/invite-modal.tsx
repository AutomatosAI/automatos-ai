'use client'

import { useState } from 'react'
import { Mail, ShieldAlert } from 'lucide-react'
import { apiClient } from '@/lib/api-client'
import { themeErrorMessage, useStepUp } from '@/lib/theme-host/api'
import {
  Dialog,
  DialogContent,
  DialogHeader,
  DialogTitle,
  DialogFooter,
} from '@/components/ui/dialog'

const WORKSPACE_NOT_READY = 'Workspace is not ready yet. Please try again.'

/**
 * PRD-261 A-07f (#1157): every invitation grants access, so in SaaS it needs a sign-in from the
 * last few minutes (orchestrator/api/team.py `STEP_UP`). Called through `useStepUp`, so a refusal
 * opens Clerk's "confirm it's you" and the invitation is sent once more; local sends it as is.
 */
function postInvite(workspaceId: string, email: string, role: string) {
    if (!workspaceId.trim()) {
        return Promise.reject(new Error(WORKSPACE_NOT_READY))
    }
    return apiClient.post(`/api/workspaces/${workspaceId}/team/invite`, { email, role })
}

interface InviteModalProps {
    isOpen: boolean
    onClose: () => void
    onInvite: () => void
    workspaceId: string | null
}

export function InviteModal({ isOpen, onClose, onInvite, workspaceId }: InviteModalProps) {
    const [email, setEmail] = useState('')
    const [role, setRole] = useState('editor')
    const [loading, setLoading] = useState(false)
    const [error, setError] = useState<string | null>(null)
    const sendInvite = useStepUp(postInvite)
    const trimmedWorkspaceId = workspaceId?.trim() ?? ''

    const handleSubmit = async (e: React.FormEvent) => {
        e.preventDefault()
        if (!trimmedWorkspaceId) {
            setError(WORKSPACE_NOT_READY)
            return
        }
        setError(null)
        setLoading(true)

        try {
            await sendInvite(trimmedWorkspaceId, email, role)
            onInvite()
            onClose()
            setEmail('')
            setRole('editor')
        } catch (err) {
            console.error("Invite failed:", err)
            setError(themeErrorMessage(err))
        } finally {
            setLoading(false)
        }
    }

    return (
        <Dialog open={isOpen} onOpenChange={onClose}>
            <DialogContent>
                <DialogHeader>
                    <DialogTitle>Invite Team Member</DialogTitle>
                </DialogHeader>

                <form onSubmit={handleSubmit} className="space-y-4">
                    {error && (
                        <div className="p-3 bg-red-500/10 border border-red-500/20 rounded-lg flex items-start gap-3 text-red-400 text-sm">
                            <ShieldAlert className="w-5 h-5 flex-shrink-0" />
                            <span>{error}</span>
                        </div>
                    )}

                    <div className="space-y-2">
                        <label htmlFor="invite-member-email" className="text-sm font-medium text-muted-foreground">
                            Email Address
                        </label>
                        <div className="relative">
                            <Mail className="absolute left-3 top-3 w-4 h-4 text-muted-foreground" />
                            <input
                                id="invite-member-email"
                                type="email"
                                required
                                value={email}
                                onChange={(e) => setEmail(e.target.value)}
                                className="w-full bg-secondary/30 border border-white/10 rounded-lg pl-9 pr-4 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-warning/50 transition-all placeholder:text-muted-foreground/50"
                                placeholder="colleague@company.com"
                            />
                        </div>
                        <p className="text-xs text-muted-foreground">
                            We&apos;ll send them an invite to join this workspace.
                        </p>
                    </div>

                    <div className="space-y-2">
                        <label htmlFor="invite-member-role" className="text-sm font-medium text-muted-foreground">
                            Role
                        </label>
                        <select
                            id="invite-member-role"
                            value={role}
                            onChange={(e) => setRole(e.target.value)}
                            className="w-full bg-secondary/30 border border-white/10 rounded-lg px-4 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-warning/50 max-h-40"
                        >
                            <option value="admin">Admin</option>
                            <option value="editor">Editor</option>
                            <option value="viewer">Viewer</option>
                        </select>
                    </div>

                    <DialogFooter>
                        <button
                            type="button"
                            onClick={onClose}
                            className="px-4 py-2 text-sm font-medium text-muted-foreground hover:text-foreground transition-colors"
                            disabled={loading}
                        >
                            Cancel
                        </button>
                        <button
                            type="submit"
                            disabled={loading || !trimmedWorkspaceId}
                            className="px-4 py-2 bg-warning hover:bg-warning/90 text-white rounded-lg text-sm font-medium transition-colors disabled:opacity-50 disabled:cursor-not-allowed flex items-center gap-2"
                        >
                            {loading ? 'Sending...' : 'Send Invitation'}
                        </button>
                    </DialogFooter>
                </form>
            </DialogContent>
        </Dialog>
    )
}
