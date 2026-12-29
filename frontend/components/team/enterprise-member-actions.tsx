'use client'

/**
 * PRD-277 US-504 — an install admin's two buttons on a member's row, in enterprise:
 *   End sessions  → POST /api/v1/auth/people/{user_id}/sessions/revoke (signed out everywhere)
 *   Deactivate    → POST /api/v1/auth/people/{user_id}/deactivate (no sign-in until reactivated)
 * Each asks first, and each needs a recent sign-in (step-up: the browser signs in again, and the
 * admin presses the button once more on return). TeamManagement renders this only in enterprise;
 * anyone but an install admin (the API's role, through the enterprise session) sees nothing. The
 * API checks the admin; the buttons only spare a request it would refuse.
 */
import { useState } from 'react'
import { LogOut, UserX } from 'lucide-react'
import { toast } from 'sonner'

import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { Button } from '@/components/ui/button'
import { deactivatePerson, endSessionsOf } from '@/lib/enterprise/auth-api'
import { actionErrorMessage } from '@/lib/enterprise/messages'
import { isInstallAdmin, systemRoleOf, useEnterpriseSession } from '@/lib/enterprise/session-context'
import { useEnterpriseStepUp } from '@/lib/enterprise/step-up'

import { displayName } from './team-format'
import type { TeamMember } from './team-types'

interface EnterpriseMemberActionsProps {
  readonly member: TeamMember
  readonly onChanged: () => void
  readonly onError?: (message: string | null) => void
}

type AccessChange = 'end-sessions' | 'deactivate'

/** What each button asks (PRD-315 8.5), and the word on the button that answers it. */
const QUESTIONS: Readonly<Record<AccessChange, (who: string) => { title: string; description: string; confirmLabel: string }>> = {
  'end-sessions': (who) => ({
    title: `Sign ${who} out everywhere?`,
    description: 'Every session they have ends now. They can sign in again.',
    confirmLabel: 'Sign out',
  }),
  deactivate: (who) => ({
    title: `Deactivate ${who}?`,
    description: 'They are signed out and cannot sign in until they are reactivated.',
    confirmLabel: 'Deactivate',
  }),
}

export function EnterpriseMemberActions({ member, onChanged, onError }: EnterpriseMemberActionsProps) {
  const installAdmin = isInstallAdmin(systemRoleOf(useEnterpriseSession()))
  const endSessions = useEnterpriseStepUp(endSessionsOf)
  const deactivate = useEnterpriseStepUp(deactivatePerson)
  const userId = Number(member.user_id)
  const who = displayName(member)
  const [asking, setAsking] = useState<AccessChange | null>(null)
  if (!installAdmin) return null

  const ask = (change: AccessChange) => {
    if (Number.isSafeInteger(userId)) setAsking(change)
  }

  // A refusal is said and rethrown, which keeps the question open to try again.
  const run = async (change: AccessChange) => {
    onError?.(null)
    try {
      await (change === 'deactivate' ? deactivate(userId) : endSessions(userId))
    } catch (error) {
      console.error('[team] the access change failed', error)
      const message = actionErrorMessage(error)
      toast.error(message)
      onError?.(message)
      throw error
    }
    onChanged()
  }

  return (
    <>
      <Button
        variant="ghost"
        size="icon"
        title="End sessions"
        aria-label={`End ${who}'s sessions`}
        onClick={() => ask('end-sessions')}
        className="text-muted-foreground/70 hover:text-foreground hover:bg-white/10 focus-visible:text-foreground focus-visible:bg-white/10 transition-colors"
      >
        <LogOut className="w-4 h-4" aria-hidden="true" />
      </Button>
      <Button
        variant="ghost"
        size="icon"
        title="Deactivate"
        aria-label={`Deactivate ${who}`}
        onClick={() => ask('deactivate')}
        className="text-muted-foreground/70 hover:text-red-400 hover:bg-red-400/10 focus-visible:text-red-400 focus-visible:bg-red-400/10 transition-colors"
      >
        <UserX className="w-4 h-4" aria-hidden="true" />
      </Button>
      {asking && (
        <DeleteConfirmation
          open
          onOpenChange={(next) => !next && setAsking(null)}
          {...QUESTIONS[asking](who)}
          onConfirm={() => run(asking)}
        />
      )}
    </>
  )
}
