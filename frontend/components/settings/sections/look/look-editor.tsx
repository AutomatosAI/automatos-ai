'use client'

/**
 * PRD-301 §4.7 — what every part of the look editor shares: the layer (You › Look or Workspace look), the read,
 * the look under a person's, the draft, whether the person may only read, the errors to show (the check's, and the
 * server's for the draft it refused), and the one way to change the draft.
 *
 * A group is read-only for the whole section when the person may only read it (D29), and in You › Look when the
 * workspace locked it ("Set by your workspace"). Density and motion are never locked (D8).
 */
import { createContext, useContext } from 'react'

import type { StudioLook, StudioLookError, StudioLookState } from '@/lib/studio-look/contract'
import type { LookDraft, LookLayer } from '@/lib/studio-look/draft'
import type { LookGroup } from '@/lib/studio-look/draft-compare'

export interface LookEditor {
  readonly layer: LookLayer
  readonly state: StudioLookState
  /** The look under the person's: the workspace look, else the *Studio* preset. */
  readonly base: StudioLook
  readonly draft: LookDraft
  /** The person may read the section and change nothing (D29). */
  readonly readOnly: boolean
  /** The check's errors for the draft, then the server's for the draft it refused. */
  readonly errors: readonly StudioLookError[]
  /** The draft's areas (the groups, or the presets row) that differ from the read: not saved yet. */
  readonly unsaved: readonly string[]
  /** Why the heading weight moved with the last heading font picked; null when it did not. */
  readonly weightNote: string | null
  /** Replaces the draft with `change(draft)`. */
  update(change: (draft: LookDraft) => LookDraft): void
  /** A heading font picked, the weight moved to one it ships (§4.6). */
  pickHeading(fontId: string): void
}

const LookEditorContext = createContext<LookEditor | null>(null)

export const LookEditorProvider = LookEditorContext.Provider

export function useLookEditor(): LookEditor {
  const editor = useContext(LookEditorContext)
  if (!editor) throw new Error('useLookEditor must be used inside the look editor')
  return editor
}

/** In You › Look, the workspace locked this group. */
export function isLockedForMe(editor: Pick<LookEditor, 'layer' | 'draft'>, group: LookGroup): boolean {
  return editor.layer === 'mine' && group !== 'density' && editor.draft.locks[group]
}

/** The group draws its values as words and no control. */
export function isGroupReadOnly(editor: Pick<LookEditor, 'layer' | 'draft' | 'readOnly'>, group: LookGroup): boolean {
  return editor.readOnly || isLockedForMe(editor, group)
}
