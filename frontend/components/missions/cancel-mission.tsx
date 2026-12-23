'use client'

/** PRD-315 7.4: a Mission is cancelled from its page and from its card's menu. Both ask first, and say what is lost. */
import { useState } from 'react'
import { X } from 'lucide-react'
import { toast } from 'sonner'

import { CancelConfirm } from '@/components/command-center/cancel-confirm'
import { cancelMissionWords } from '@/components/command-center/cancel-words'
import { TOUCH_TARGET } from '@/components/shared/fold/chips'
import { Button } from '@/components/ui/button'
import { useCancelMission } from '@/hooks/use-missions-api'
import { cn } from '@/lib/utils'

export interface CancelMissionProps {
  readonly missionId: string
  /** What the Mission is called on the page the question is asked from. */
  readonly name: string
}

export interface CancelMissionConfirmProps extends CancelMissionProps {
  readonly open: boolean
  readonly onOpenChange: (open: boolean) => void
}

export function CancelMissionConfirm({ missionId, name, open, onOpenChange }: CancelMissionConfirmProps) {
  const cancel = useCancelMission()
  const cancelIt = async () => {
    try {
      await cancel.mutateAsync(missionId)
    } catch (error) {
      toast.error(error instanceof Error && error.message ? error.message : 'Could not cancel the Mission')
      throw error  // the dialog stays open, so the person can try again
    }
  }
  return <CancelConfirm words={cancelMissionWords(name)} open={open} onOpenChange={onOpenChange} onConfirm={cancelIt} />
}

/** The Mission page's Cancel. */
export function CancelMissionButton({ missionId, name }: CancelMissionProps) {
  const [asking, setAsking] = useState(false)
  return (
    <>
      <Button
        variant="outline"
        size="sm"
        className={cn('text-destructive border-destructive/30', TOUCH_TARGET)}
        onClick={() => setAsking(true)}
      >
        <X className="w-3.5 h-3.5 mr-1.5" />
        Cancel
      </Button>
      <CancelMissionConfirm missionId={missionId} name={name} open={asking} onOpenChange={setAsking} />
    </>
  )
}
