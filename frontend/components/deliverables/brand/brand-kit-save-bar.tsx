'use client'

/**
 * PRD-315 6.7 — the one Save of the kit's cards, under the last of them. It says which cards hold a change not saved
 * yet, or why the kit cannot be saved now, so a closed card never hides either. In the Studio page's own scroller it
 * stays at the foot of the screen while the cards are on it; Classic scrolls the window, and has it where the cards end.
 */
import { TOUCH_TARGET } from '@/components/shared/fold/chips'
import { SAVE, SAVING, UNSAVED_CHANGES, unsavedOn } from '@/components/shared/page/page-copy'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import { KIT_CARD_TITLES, type KitCardId } from './brand-kit-card-ids'
import type { BrandKitForm } from './use-brand-kit-form'

export const SAVES_THE_CARDS_ABOVE = 'Saves all the cards above.'

/** A stuck box stops at its scroller's padding, which on these pages is the room kept for Ask Auto: it goes past it. */
const STAYS_IN_VIEW = '[.cc-page_&]:sticky [.cc-page_&]:bottom-[calc(-1*var(--ask-auto-room,0px))] [.cc-page_&]:z-10'

interface KitSaveBarProps {
  readonly form: Pick<BrandKitForm, 'save' | 'saving' | 'voiceProblem'>
  readonly unsaved: readonly KitCardId[]
}

function barNote(voiceProblem: string | null, unsaved: readonly KitCardId[]): string {
  if (voiceProblem) return voiceProblem
  if (unsaved.length === 0) return SAVES_THE_CARDS_ABOVE
  return `${UNSAVED_CHANGES} ${unsavedOn(unsaved.map((id) => KIT_CARD_TITLES[id]))}`
}

export function KitSaveBar({ form, unsaved }: KitSaveBarProps) {
  return (
    <div data-testid="kit-save-bar" className={cn('flex items-center gap-3 rounded-lg border border-border bg-card py-3 pl-4 pr-16', STAYS_IN_VIEW)}>
      <Button type="button" className={cn('shrink-0', TOUCH_TARGET)} onClick={form.save} disabled={form.saving || form.voiceProblem !== null}>
        {form.saving ? SAVING : SAVE}
      </Button>
      <p role="status" className="m-0 min-w-0 text-[13px] leading-snug text-muted-foreground">{barNote(form.voiceProblem, unsaved)}</p>
    </div>
  )
}
