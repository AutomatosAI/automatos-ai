'use client'

/**
 * PRD-293 §4.5 — a dangerous action at the foot of a section's side column: a dashed block tinted with the
 * destructive token, its title, one line, and its button. The button opens the confirm box, which lists what
 * will change and has a box to tick before its button works. It takes no part in the section's Save.
 */
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { DESTRUCTIVE_OUTLINE_BUTTON } from '@/components/shared/fold/chips'
import { ConfirmWithTick, type ConfirmWords } from './confirm-with-tick'
import { useInstantSave } from './use-instant-save'

export interface DangerActionProps {
  /** "Reset this section" */
  readonly title: string
  /** "3 settings go back to their defaults. You are asked first." */
  readonly description: string
  /** The block's button: "Reset this section". */
  readonly actionLabel: string
  readonly confirm: ConfirmWords
  /** Does the action; rejects when refused (the box stays open and says why). */
  readonly onConfirm: () => Promise<void>
  /** Nothing to do yet (nothing to reset): the button waits. */
  readonly disabled?: boolean
  /** Called each time the confirm box opens: a section that reads what will change reads it then. */
  readonly onOpen?: () => void
  /** What the confirm box lists is still being read: its button waits. */
  readonly waiting?: boolean
  readonly testId?: string
}

export function DangerAction(props: DangerActionProps) {
  const { title, description, actionLabel, confirm, onConfirm, disabled, onOpen, waiting, testId } = props
  const [open, setOpen] = useState(false)
  const action = useInstantSave()
  const confirmed = async () => {
    if (await action.run(onConfirm)) setOpen(false)
  }
  const opened = () => {
    action.reset()
    setOpen(true)
    onOpen?.()
  }
  return (
    <section
      data-testid={testId}
      className="flex flex-col gap-2.5 rounded-lg border border-dashed border-destructive/60 bg-destructive/5 px-[18px] py-4"
    >
      <h2 className="m-0 text-[13.5px] font-semibold leading-snug text-foreground">{title}</h2>
      <p className="m-0 text-[12.5px] leading-normal text-muted-foreground">{description}</p>
      <div className="flex">
        <Button type="button" variant="outline" className={DESTRUCTIVE_OUTLINE_BUTTON} disabled={disabled} onClick={opened}>
          {actionLabel}
        </Button>
      </div>
      <ConfirmWithTick
        open={open}
        words={confirm}
        busy={action.phase === 'saving' || waiting === true}
        refused={action.refused}
        onConfirm={() => { void confirmed() }}
        onCancel={() => setOpen(false)}
      />
    </section>
  )
}
