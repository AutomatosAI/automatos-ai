'use client'

/**
 * PRD-291 §4.5, shared by PRD-293 US-401 — a page's head Save, on when anything is unsaved, and the bar (64
 * high) at the foot of the page while something is: "Unsaved changes", where, Discard and Save. A failed Save's
 * sentence stays on the bar until the next Save or a Discard. Someone who may not edit has neither. On a phone
 * the bar is fixed at the foot of the screen, its two buttons equal.
 *
 * The words, the test ids and the sentence that says where the changes are come from the page, with the
 * shared words and "on A and B" by default.
 */
import { Loader2 } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'
import { DISCARD, SAVE, SAVING, UNSAVED_CHANGES, unsavedOn } from '../page-copy'
import { useDraft } from './draft-registry'
import type { DraftState } from './draft-registry'

export interface SaveBarWords {
  readonly save: string
  readonly saving: string
  readonly discard: string
  readonly unsaved: string
}

export const SAVE_BAR_WORDS: SaveBarWords = { save: SAVE, saving: SAVING, discard: DISCARD, unsaved: UNSAVED_CHANGES }

const SAVE_BAR_CLASS =
  'sticky bottom-0 z-20 flex h-16 shrink-0 items-center gap-3 border-t border-border bg-card px-4 md:px-10 max-md:fixed max-md:inset-x-0'

export interface SaveButtonProps {
  readonly canEdit: boolean
  /** `save-button` by default. */
  readonly testId?: string
  readonly words?: Partial<SaveBarWords>
}

export function SaveButton({ canEdit, testId = 'save-button', words }: SaveButtonProps) {
  const draft = useDraft()
  if (!canEdit) return null
  const said = { ...SAVE_BAR_WORDS, ...words }
  return (
    <Button
      type="button" data-testid={testId} disabled={!draft.dirty || draft.saving || draft.blocked !== null}
      title={draft.blocked ?? undefined} onClick={() => { void draft.saveAll() }}
    >
      {draft.saving && <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" />}
      {draft.saving ? said.saving : said.save}
    </Button>
  )
}

const NOTICE_CLASS = 'min-w-0 flex-1 truncate text-xs'

interface BarNotice {
  readonly text: string
  readonly role: 'alert' | 'status'
  readonly testId: string
  readonly className: string
}

/** The last Save's failure, else why Save is off (PRD-301: a look that does not read), else nothing. */
function noticeOf(draft: Pick<DraftState, 'failure' | 'blocked'>): BarNotice | null {
  if (draft.failure) return { text: draft.failure, role: 'alert', testId: 'save-bar-failure', className: cn(NOTICE_CLASS, 'text-destructive') }
  if (draft.blocked) return { text: draft.blocked, role: 'status', testId: 'save-bar-blocked', className: cn(NOTICE_CLASS, 'text-foreground') }
  return null
}

export interface SaveBarProps {
  readonly canEdit: boolean
  /** Says where the unsaved changes are, from the dirty areas' labels; "on A and B" by default. */
  readonly describe?: (labels: readonly string[]) => string
  readonly words?: Partial<SaveBarWords>
  /** `save-bar` by default. */
  readonly testId?: string
  /** Classes merged onto the bar (a page's own padding). */
  readonly className?: string
}

export function SaveBar({ canEdit, describe = unsavedOn, words, testId = 'save-bar', className }: SaveBarProps) {
  const draft = useDraft()
  if (!canEdit || !draft.dirty) return null
  const said = { ...SAVE_BAR_WORDS, ...words }
  const where = describe(draft.dirtyLabels)
  const notice = noticeOf(draft)
  return (
    <div role="region" aria-label={said.unsaved} data-testid={testId} className={cn(SAVE_BAR_CLASS, className)}>
      <span className="h-2 w-2 shrink-0 rounded-full bg-warning" aria-hidden="true" />
      <span className="text-sm font-medium text-foreground">{said.unsaved}</span>
      {where && <span className="hidden truncate text-xs text-muted-foreground sm:inline">{where}</span>}
      {notice && (
        <span role={notice.role} data-testid={notice.testId} className={notice.className} title={notice.text}>{notice.text}</span>
      )}
      <span className={notice ? 'hidden' : 'flex-1'} aria-hidden="true" />
      <div className="flex shrink-0 gap-2 max-md:flex-1 max-md:justify-end">
        <Button type="button" variant="outline" className="max-md:flex-1" disabled={draft.saving} onClick={draft.discardAll}>{said.discard}</Button>
        <Button
          type="button" className="max-md:flex-1" disabled={draft.saving || draft.blocked !== null}
          onClick={() => { void draft.saveAll() }}
        >
          {draft.saving && <Loader2 className="mr-2 h-4 w-4 animate-spin" aria-hidden="true" />}
          {said.save}
        </Button>
      </div>
    </div>
  )
}
