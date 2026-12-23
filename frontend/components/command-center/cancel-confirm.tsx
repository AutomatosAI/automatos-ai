'use client'

/** PRD-315 7.4: asks before a ticket or a Mission is cancelled, in the dialog a watch asks in. */
import type { SyntheticEvent } from 'react'

import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import type { CancelWords } from './cancel-words'

export interface CancelConfirmProps {
  readonly words: CancelWords
  readonly open: boolean
  readonly onOpenChange: (open: boolean) => void
  /** The dialog closes when this ends, and stays open when it throws: the caller has then said why. */
  readonly onConfirm: () => void | Promise<void>
}

const keepInside = (event: SyntheticEvent) => event.stopPropagation()

/**
 * The dialog is drawn over the page, but React still sends its clicks and keys up to the card it was opened from, and
 * that card opens on a click: they stop here.
 */
export function CancelConfirm({ words, ...dialog }: CancelConfirmProps) {
  return (
    <div role="presentation" className="contents" onClick={keepInside} onKeyDown={keepInside}>
      <DeleteConfirmation {...words} {...dialog} />
    </div>
  )
}
