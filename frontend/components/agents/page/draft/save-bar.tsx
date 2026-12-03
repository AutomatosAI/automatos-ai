'use client'

/**
 * PRD-291 §4.5 — the head's Save, on when anything is unsaved, and the bar (64 high) at the foot of the open
 * agent while something is: "Unsaved changes", on which tabs, Discard and Save. A failed Save's sentence
 * stays on the bar until the next Save or a Discard. A viewer has neither (§4.7). On a phone the bar is
 * fixed at the foot of the screen, its two buttons equal (§4.9).
 */
import { Loader2 } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { AGENT_TAB_LABELS, DISCARD, SAVE, SAVING, UNSAVED_CHANGES, unsavedOn } from '../agent-page-copy'
import { useDraft } from './draft-registry'

interface CanEditProps {
  readonly canEdit: boolean
}

export function SaveButton({ canEdit }: CanEditProps) {
  const draft = useDraft()
  if (!canEdit) return null
  return (
    <Button type="button" data-testid="agent-save" disabled={!draft.dirty || draft.saving} onClick={() => { void draft.saveAll() }}>
      {draft.saving && <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" />}
      {draft.saving ? SAVING : SAVE}
    </Button>
  )
}

export function SaveBar({ canEdit }: CanEditProps) {
  const draft = useDraft()
  if (!canEdit || !draft.dirty) return null
  const where = unsavedOn(draft.dirtyTabs.map((tab) => AGENT_TAB_LABELS[tab]))
  return (
    <div
      role="region"
      aria-label={UNSAVED_CHANGES}
      data-testid="agent-save-bar"
      className="sticky bottom-0 z-20 flex h-16 shrink-0 items-center gap-3 border-t border-border bg-card px-4 md:px-10 max-md:fixed max-md:inset-x-0"
    >
      <span className="h-2 w-2 shrink-0 rounded-full bg-warning" aria-hidden="true" />
      <span className="text-sm font-medium text-foreground">{UNSAVED_CHANGES}</span>
      {where && <span className="hidden truncate text-xs text-muted-foreground sm:inline">{where}</span>}
      {draft.failure && (
        <span role="alert" className="min-w-0 flex-1 truncate text-xs text-destructive" title={draft.failure}>{draft.failure}</span>
      )}
      <span className={draft.failure ? 'hidden' : 'flex-1'} aria-hidden="true" />
      <div className="flex shrink-0 gap-2 max-md:flex-1 max-md:justify-end">
        <Button type="button" variant="outline" className="max-md:flex-1" disabled={draft.saving} onClick={draft.discardAll}>{DISCARD}</Button>
        <Button type="button" className="max-md:flex-1" disabled={draft.saving} onClick={() => { void draft.saveAll() }}>
          {draft.saving && <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" />}
          {SAVE}
        </Button>
      </div>
    </div>
  )
}
