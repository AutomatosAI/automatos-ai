'use client'

/** PRD-316 §4 — a change's card in the approvals inbox: it opens the change to read and sign, in place of Approve. */
import { useState } from 'react'
import { KeyRound } from 'lucide-react'

import { CARD_ACTION_BUTTON, CARD_ACTION_ICON } from '@/components/command-center/card-actions'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'

import { ChangeReading } from './change-reading'
import { READ_AND_SIGN } from './words'

interface ReadAndSignProps {
  readonly changeId: string
  readonly reason: string | null
  /** The card's lead, which says what the button is about. */
  readonly describedBy?: string
}

export function ReadAndSign({ changeId, reason, describedBy }: ReadAndSignProps) {
  const [open, setOpen] = useState(false)
  return (
    <>
      <Button size="sm" onClick={() => setOpen(true)} className={CARD_ACTION_BUTTON} aria-describedby={describedBy}>
        <KeyRound className={CARD_ACTION_ICON} /> {READ_AND_SIGN}
      </Button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent size="lg">
          <DialogHeader>
            <DialogTitle>{READ_AND_SIGN}</DialogTitle>
            <DialogDescription>{reason}</DialogDescription>
          </DialogHeader>
          <ChangeReading changeId={changeId} />
        </DialogContent>
      </Dialog>
    </>
  )
}
