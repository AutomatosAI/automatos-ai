'use client'

/**
 * PRD-300, the "Tell Auto" bar — the save band, docked right above the bar (the design's "Save and approval"): the
 * changes kept and not saved (or, for a new dashboard, that nothing is saved yet), the approval sentence where the
 * edition asks for one, Discard, which asks first, and Save. Drawn inverse: the text colour as its surface. It is the
 * band the page had above the tiles, moved: its name ("Draft") and its buttons are the same.
 */
import { useState } from 'react'

import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from '@/components/ui/alert-dialog'
import { Button, buttonVariants } from '@/components/ui/button'
import { DISCARD, DRAFT, DRAFTED_WITH_AUTO, KEEP_CHANGING } from '@/lib/dashboards/labels'
import { cn } from '@/lib/utils'

import { BAR_CONTROL } from './bar-look'

export interface DockBandProps {
  readonly words: string
  /** The line beside the words (the approval sentence, or that Auto never sees the figures), or null. */
  readonly line: string | null
  /** The save's words; null for a draft that cannot be saved. */
  readonly save: string | null
  readonly saving: boolean
  /** The question Discard asks first. */
  readonly discardTitle: string
  readonly discardLine: string
  /** EU AI Act Art. 50 provenance pill when the pending draft/edits came from Auto. */
  readonly aiDrafted?: boolean
  readonly onDiscard: () => void
  readonly onSave: () => void
}

function DiscardAsk({ open, onOpenChange, title, line, onDiscard }: {
  open: boolean
  onOpenChange: (open: boolean) => void
  title: string
  line: string
  onDiscard: () => void
}) {
  return (
    <AlertDialog open={open} onOpenChange={onOpenChange}>
      <AlertDialogContent className="max-w-[440px]">
        <AlertDialogHeader>
          <AlertDialogTitle className="font-serif text-[21px] font-medium">{title}</AlertDialogTitle>
          <AlertDialogDescription className="text-[13px]">{line}</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter className="gap-2">
          <AlertDialogCancel className={cn(buttonVariants({ variant: 'outline' }), BAR_CONTROL)}>{KEEP_CHANGING}</AlertDialogCancel>
          <AlertDialogAction className={cn(buttonVariants({ variant: 'destructive' }), BAR_CONTROL)} onClick={onDiscard}>
            {DISCARD}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  )
}

export function DockBand(props: DockBandProps) {
  const { words, line, save, saving, onSave } = props
  const [asking, setAsking] = useState(false)
  return (
    <div
      role="region"
      aria-label={DRAFT}
      className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-[14px] bg-foreground py-2.5 pl-4 pr-2.5 text-background shadow-md"
      data-testid="draft-band"
    >
      <span className="flex min-w-0 flex-1 flex-col">
        <span className="flex flex-wrap items-center gap-2">
          <b className="text-[13.5px] font-semibold">{words}</b>
          {props.aiDrafted && (
            <span
              data-testid="eu-ai-act-provenance-badge"
              className="rounded-full bg-background/15 px-2 py-0.5 text-[11px] font-medium"
            >
              {DRAFTED_WITH_AUTO}
            </span>
          )}
        </span>
        {line !== null && <span className="text-[12.5px] opacity-80">{line}</span>}
      </span>
      <span className="flex flex-wrap gap-2">
        <Button type="button" variant="ghost" className={cn(BAR_CONTROL, 'text-background hover:bg-background/10 hover:text-background')} onClick={() => setAsking(true)}>
          {DISCARD}
        </Button>
        {save !== null && (
          <Button type="button" className={cn(BAR_CONTROL, 'bg-background text-foreground hover:bg-background/90')} disabled={saving} onClick={onSave}>
            {save}
          </Button>
        )}
      </span>
      <DiscardAsk open={asking} onOpenChange={setAsking} title={props.discardTitle} line={props.discardLine} onDiscard={props.onDiscard} />
    </div>
  )
}
