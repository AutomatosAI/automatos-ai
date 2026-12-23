'use client'

/**
 * PRD-307 §4.3 — the "Versions and tests" button beside one of a workspace's own prompts: an agent's persona, Auto's
 * personality, a Playbook step. It opens the prompt's dialog, which loads only then.
 *
 * The page behind keeps its own Save. Words typed there and not saved yet are handed over (`unsavedWords`): the dialog
 * starts with them, so they can be saved as a draft and tested, which is the only way in where the install asks for a
 * passing test first. When other words went live, the page is told once, as the dialog closes (`onChanged`): it
 * shows them in place of what it had.
 */
import { useState } from 'react'
import dynamic from 'next/dynamic'

import { Button } from '@/components/ui/button'
import { OUTLINE_BUTTON } from '@/components/shared/fold/chips'
import type { WorkspacePromptKind } from '@/lib/api/workspace-prompts'
import { cn } from '@/lib/utils'

import { HELD_LINE, TRIGGER_LINE, TRIGGER_LINE_READ_ONLY, VERSIONS_AND_TESTS } from './copy'

const WorkspacePromptDialog = dynamic(() => import('./workspace-prompt-dialog').then((module) => module.WorkspacePromptDialog))

export interface VersionsAndTestsProps {
  readonly kind: WorkspacePromptKind
  /** What the kind names its prompt by (`workspace-prompts.ts`). */
  readonly target: string
  /** The person may read this prompt and not change it. */
  readonly readOnly?: boolean
  /** This prompt's words as typed on the page behind and not saved yet; null: none. */
  readonly unsavedWords?: string | null
  /** The page behind has an unsaved change that is not words, so the button waits for it. */
  readonly held?: boolean
  /** One more sentence under the button. */
  readonly note?: string
  /** One more sentence at the top of the dialog. */
  readonly dialogNote?: string
  /** Other words went live while the dialog was open. */
  readonly onChanged?: (words: string) => void
  readonly className?: string
}

function lineOf({ readOnly, held }: Pick<VersionsAndTestsProps, 'readOnly' | 'held'>): string {
  if (held) return HELD_LINE
  return readOnly ? TRIGGER_LINE_READ_ONLY : TRIGGER_LINE
}

export function VersionsAndTests(props: VersionsAndTestsProps) {
  const { kind, target, readOnly = false, unsavedWords = null, held = false, note, dialogNote, onChanged, className } = props
  const [open, setOpen] = useState(false)
  const closed = (live: string | null) => {
    setOpen(false)
    if (live !== null) onChanged?.(live)
  }
  return (
    <div className={cn('flex flex-col items-start gap-1.5', className)} data-testid="versions-and-tests">
      <Button type="button" variant="outline" className={OUTLINE_BUTTON} disabled={held} onClick={() => setOpen(true)}>
        {VERSIONS_AND_TESTS}
      </Button>
      <p className="m-0 max-w-prose text-xs text-muted-foreground">{[lineOf({ readOnly, held }), note].filter(Boolean).join(' ')}</p>
      {open && (
        <WorkspacePromptDialog
          kind={kind} target={target} readOnly={readOnly} startWith={readOnly ? null : unsavedWords} note={dialogNote}
          onClose={closed}
        />
      )}
    </div>
  )
}
