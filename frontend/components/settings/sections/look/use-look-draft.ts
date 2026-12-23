'use client'

/**
 * PRD-301 §4.7 (US-302, US-304) — the look editor's draft, and the draft as one part of the section's Save.
 *
 * The draft starts from the read (`startDraft`) and holds nothing of its own until a control changes it. It is
 * dirty while it differs from where it started: in Your look by the look's values; in Workspace look also by the
 * preset it is based on and by the locks. Its areas are the groups that differ, so the Save bar and the leave
 * question name them.
 *
 * Save is off, with the reason, while the check finds a pair that does not read (D17). A save the server refuses
 * keeps the draft, and the server's errors show at their fields until the draft changes. A save that lands clears
 * the draft: the read, already refreshed, is where it starts again.
 *
 * What the person changed lives above the section frame (`useLookEdits`), so the main column and the side column's
 * preview read the same draft (`useLookEditorState`); the Save part registers inside the frame's draft
 * (`useLookDraftPart`).
 */
import { useMemo, useState, type Dispatch, type SetStateAction } from 'react'

import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import type { DraftArea } from '@/components/shared/page/draft/draft-registry'
import { LOCKABLE_GROUPS } from '@/lib/studio-look/contract'
import type { StudioLook, StudioLookError, StudioLookState } from '@/lib/studio-look/contract'
import { lookErrors, pickHeadingFont, startDraft } from '@/lib/studio-look/draft'
import type { LookDraft, LookLayer } from '@/lib/studio-look/draft'
import { LOOK_GROUPS, differingGroups, sameLocks, sameLook } from '@/lib/studio-look/draft-compare'
import { GROUP_TITLES, LOOK_TITLES, PRESETS_TITLE, saveBlocked, weightMoved } from './copy'
import type { LookEditor } from './look-editor'

const PART_ID = 'studio-look'
/** A Workspace look whose values stayed the same while the preset it is based on changed. */
export const PRESETS_AREA = 'presets'

/** The section's areas: the presets row, then one per group card. */
export const LOOK_AREAS: readonly DraftArea[] = [
  { id: PRESETS_AREA, label: PRESETS_TITLE },
  ...LOOK_GROUPS.map((group) => ({ id: group, label: GROUP_TITLES[group] })),
]

/** The areas the draft differs from where it started in, in the section's order. */
function dirtyAreas(draft: LookDraft, start: LookDraft): readonly string[] {
  const groups = new Set<string>(differingGroups(draft.look, start.look))
  LOCKABLE_GROUPS.filter((group) => draft.locks[group] !== start.locks[group]).forEach((group) => groups.add(group))
  const presetOnly = groups.size === 0 && draft.look.preset !== start.look.preset
  return presetOnly ? [PRESETS_AREA] : LOOK_AREAS.map((area) => area.id).filter((id) => groups.has(id))
}

function isDirty(draft: LookDraft, start: LookDraft): boolean {
  if (!sameLook(draft.look, start.look)) return true
  return draft.layer === 'workspace' && (draft.look.preset !== start.look.preset || !sameLocks(draft.locks, start.locks))
}

export interface LookDraftOptions {
  readonly layer: LookLayer
  readonly state: StudioLookState
  readonly base: StudioLook
  readonly readOnly: boolean
  /** Stores the draft; rejects with the server's refusal. */
  readonly onSave: (draft: LookDraft) => Promise<void>
  /** The errors of the last refusal, field by field. */
  readonly refusedErrors: readonly StudioLookError[]
}

/** What the Save part needs besides the editor. */
export interface LookDraftControl {
  readonly start: LookDraft
  readonly dirty: boolean
  /** The check's own errors (not the server's): while any, Save is off. */
  readonly checked: readonly StudioLookError[]
  save(): Promise<void>
  discard(): void
}

export interface LookEditorState {
  readonly editor: LookEditor
  readonly control: LookDraftControl
}

type Edited = LookDraft | null

/** What the person did to the look since it was read; nothing at first. */
export interface LookEdits {
  readonly edited: Edited
  /** The draft the server refused last. */
  readonly refusedFor: Edited
  readonly weightNote: string | null
  readonly setEdited: Dispatch<SetStateAction<Edited>>
  readonly setRefusedFor: Dispatch<SetStateAction<Edited>>
  readonly setWeightNote: Dispatch<SetStateAction<string | null>>
}

/** Held by the page, before the look is read too, so nothing on the page is drawn afresh when it arrives. */
export function useLookEdits(): LookEdits {
  const [edited, setEdited] = useState<Edited>(null)
  const [refusedFor, setRefusedFor] = useState<Edited>(null)
  const [weightNote, setWeightNote] = useState<string | null>(null)
  return { edited, refusedFor, weightNote, setEdited, setRefusedFor, setWeightNote }
}

function controlOf(options: LookDraftOptions, draft: LookDraft, start: LookDraft, setters: {
  readonly setEdited: (change: (now: Edited) => Edited) => void
  readonly setRefusedFor: (draft: LookDraft) => void
  readonly clearNote: () => void
}, checked: readonly StudioLookError[]): LookDraftControl {
  return {
    start, checked,
    dirty: !options.readOnly && isDirty(draft, start),
    save: async () => {
      const sent = draft
      try {
        await options.onSave(sent)
      } catch (error) {
        setters.setRefusedFor(sent)
        throw error
      }
      setters.setEdited((now) => (now === null || now === sent ? null : now))
      setters.clearNote()
    },
    discard: () => {
      setters.setEdited(() => null)
      setters.clearNote()
    },
  }
}

/** The editor over a look that was read: its draft is that look with `edits` on top. */
export function useLookEditorState(options: LookDraftOptions, edits: LookEdits): LookEditorState {
  const { layer, state, base, readOnly, refusedErrors } = options
  const start = useMemo(() => startDraft(layer, state, base), [layer, state, base])
  const { edited, refusedFor, weightNote, setEdited, setRefusedFor, setWeightNote } = edits
  const draft = edited ?? start
  const checked = useMemo(() => lookErrors(draft.look), [draft.look])
  const control = controlOf(options, draft, start, { setEdited, setRefusedFor, clearNote: () => setWeightNote(null) }, checked)
  const unsaved = useMemo(() => (control.dirty ? dirtyAreas(draft, start) : []), [control.dirty, draft, start])
  const editor = useMemo<LookEditor>(() => ({
    layer, state, base, draft, readOnly, weightNote, unsaved,
    errors: refusedFor === draft ? [...checked, ...refusedErrors] : checked,
    update: (change) => setEdited((previous) => change(previous ?? start)),
    pickHeading: (fontId) => {
      const picked = pickHeadingFont(draft, fontId, state.fonts)
      setEdited(picked.draft)
      const name = state.fonts.find((font) => font.id === fontId)?.name ?? fontId
      setWeightNote(picked.movedTo === null ? null : weightMoved(name, picked.movedTo))
    },
  }), [layer, state, base, draft, readOnly, weightNote, unsaved, refusedFor, checked, refusedErrors, start, setEdited, setWeightNote])
  return { editor, control }
}

/** The draft as the section's one Save part: its areas, its label, why Save is off, save and discard. */
export function useLookDraftPart({ editor, control }: LookEditorState): void {
  useDraftPart({
    id: PART_ID,
    area: editor.unsaved,
    label: LOOK_TITLES[editor.layer],
    dirty: control.dirty,
    blocked: control.checked.length > 0 ? saveBlocked(control.checked.length) : null,
    save: control.save,
    discard: control.discard,
  })
}
