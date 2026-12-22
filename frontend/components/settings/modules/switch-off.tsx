'use client'

/**
 * PRD-288 Wave 1 (US-106) — "Switch off", for a module that is on: a confirmation that says what stops
 * (its menu entry and its key) and that nothing is deleted (§4.5 step 1). Switching it on again brings
 * it back. A module that brought agents or Playbooks also says they are paused (PRD-290 US-103).
 */
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { isStaleModuleRefusal, useSwitchModuleOff } from '@/hooks/use-modules'
import {
  SWITCH_OFF,
  SWITCH_OFF_CONFIRM,
  SWITCH_OFF_NOTHING_DELETED,
  SWITCH_OFF_PAUSES,
  pausesWhenOff,
  switchOffSentence,
} from '@/lib/modules/labels'
import type { ModuleRow } from '@/lib/modules/types'

export function SwitchOff({ row }: { row: ModuleRow }) {
  const switchOff = useSwitchModuleOff()
  const [open, setOpen] = useState(false)

  const confirm = async () => {
    try {
      await switchOff.mutateAsync(row.id)
      setOpen(false)
    } catch (error) {
      if (isStaleModuleRefusal(error)) setOpen(false) // the hook showed the server's sentence
    }
  }

  return (
    <>
      <Button size="sm" variant="outline" onClick={() => setOpen(true)}>
        {SWITCH_OFF}
      </Button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent className="sm:max-w-sm" data-testid="module-switch-off-dialog">
          <DialogHeader>
            <DialogTitle>Switch off {row.name}?</DialogTitle>
            <DialogDescription>{switchOffSentence(row)}</DialogDescription>
          </DialogHeader>
          {pausesWhenOff(row) && (
            <p className="text-sm text-muted-foreground" data-testid="module-switch-off-pauses">
              {SWITCH_OFF_PAUSES}
            </p>
          )}
          <p className="text-sm text-muted-foreground">{SWITCH_OFF_NOTHING_DELETED}</p>
          <DialogFooter>
            <Button variant="outline" onClick={() => setOpen(false)} disabled={switchOff.isLoading}>
              Cancel
            </Button>
            <Button variant="destructive" onClick={confirm} disabled={switchOff.isLoading}>
              {SWITCH_OFF_CONFIRM}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  )
}
