'use client'

/** PRD-316 — say no to a change, or take back an approval: the answer says whether the Executor had collected it. */
import { X } from 'lucide-react'
import { toast } from 'sonner'

import { CARD_ACTION_BUTTON, CARD_ACTION_ICON } from '@/components/command-center/card-actions'
import { Button } from '@/components/ui/button'
import { useDeclineChange } from '@/hooks/use-changes'
import type { ChangeSummary } from '@/lib/api/changes'
import { themeErrorMessage } from '@/lib/theme-host/api'

import { DECLINE, DECLINED_DONE, TAKE_BACK } from './words'

export function DeclineButton({ change, disabled = false }: { readonly change: ChangeSummary; readonly disabled?: boolean }) {
  const decline = useDeclineChange(change.id)
  const no = async () => {
    try {
      const answer = await decline.mutateAsync()
      const say = answer.collected ? toast.warning : toast.success
      say(answer.outcome.detail ?? DECLINED_DONE)
    } catch (error) {
      toast.error(themeErrorMessage(error))
    }
  }
  return (
    <Button size="sm" variant="outline" disabled={disabled || decline.isLoading} onClick={() => void no()} className={CARD_ACTION_BUTTON}>
      <X className={CARD_ACTION_ICON} /> {change.state === 'signed' ? TAKE_BACK : DECLINE}
    </Button>
  )
}
