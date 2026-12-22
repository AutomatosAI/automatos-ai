'use client'

/**
 * PRD-301 §4.7 (US-302 to US-304), PRD-315 8.3 — the look editor on the section frame, shared by the two Appearance
 * pages, a person's own and the workspace's: the read (GET /api/themes/studio-look), the loading shape and a failed
 * read with Retry (then no form, so a failed read is never saved over a real look), the draft as the page's one Save
 * part, and the look's cards: the head, the presets, on a person's own page their saved looks, and the four groups.
 *
 * The page gives what stands around them: its theme part above (which reads for itself, so it stays in use while the
 * look is out or failed), what the side column holds besides the live preview, and the open and closed state of
 * every card on the page, the look's included (`LOOK_CARDS`).
 *
 * What the person changed is held above the frame, so the main column and the preview in the side column read one
 * draft; its Save part registers inside the frame's draft. The workspace look is read-only for anyone the server says
 * may not manage it, as well as for a reader (D29).
 */
import { useMemo, type ReactNode } from 'react'

import { PartState } from '@/components/settings/parts/part-state'
import { SectionFrame } from '@/components/settings/parts/section-frame'
import { SECTION_READY, sectionReadOf } from '@/components/settings/parts/section-read'
import { OpenCloseAll } from '@/components/shared/fold/settings-card'
import type { CardState } from '@/components/shared/fold/use-card-state'
import { useStudioLook } from '@/hooks/use-studio-look'
import type { SettingsSectionId } from '@/lib/settings/sections'
import type { StudioLook, StudioLookError, StudioLookState } from '@/lib/studio-look/contract'
import { workspaceBase } from '@/lib/studio-look/draft'
import type { LookDraft, LookLayer } from '@/lib/studio-look/draft'
import { LOOK_GROUPS } from '@/lib/studio-look/draft-compare'
import { ColoursCard } from './colours-card'
import { EditingToneProvider } from './editing-tone'
import { FAILED_DETAIL, LOOK_TITLES } from './copy'
import { DensityCard } from './density-card'
import { FontsCard } from './fonts-card'
import { LookEditorProvider } from './look-editor'
import { LookHead } from './look-head'
import { LookPreview } from './look-preview'
import { PresetsRow } from './presets-row'
import { SAVED_LOOKS_CARD, SavedLooksRow } from './saved-looks-row'
import { ShapeCard } from './shape-card'
import { LOOK_AREAS, PRESETS_AREA, useLookDraftPart, useLookEditorState, useLookEdits } from './use-look-draft'
import type { LookDraftOptions, LookEditorState, LookEdits } from './use-look-draft'

const LOADING_CARDS = 3
/** The look's cards on each page, in order: the page lists them among its own. */
export const LOOK_CARDS: Readonly<Record<LookLayer, readonly string[]>> = {
  mine: [PRESETS_AREA, SAVED_LOOKS_CARD, ...LOOK_GROUPS],
  workspace: [PRESETS_AREA, ...LOOK_GROUPS],
}

/** How a section stores its draft: the person's fields, or the workspace look and its locks. */
export interface LookEditorWrite {
  readonly save: (draft: LookDraft, state: StudioLookState, base: StudioLook) => Promise<void>
  /** The last refusal's errors, field by field. */
  readonly errors: readonly StudioLookError[]
}

interface LookCardsProps {
  readonly editorState: LookEditorState
  readonly cards: CardState
}

function LookCards({ editorState, cards }: LookCardsProps) {
  useLookDraftPart(editorState)
  const { layer } = editorState.editor
  return (
    <div className="flex flex-col gap-4" data-testid={`look-editor-${layer}`}>
      <LookHead />
      <PresetsRow opening={cards.bind(PRESETS_AREA)} />
      {layer === 'mine' && <SavedLooksRow opening={cards.bind(SAVED_LOOKS_CARD)} />}
      <ColoursCard opening={cards.bind('colours')} />
      <FontsCard opening={cards.bind('fonts')} />
      <ShapeCard opening={cards.bind('shape')} />
      <DensityCard opening={cards.bind('density')} />
    </div>
  )
}

export interface LookEditorFrameProps {
  /** The page the editor is on. */
  readonly section: SettingsSectionId
  readonly layer: LookLayer
  readonly readOnly: boolean
  readonly write: LookEditorWrite
  /** Which of the page's cards are open: its theme cards and the look's. */
  readonly cards: CardState
  /** The page's theme part, above the look. */
  readonly themes: ReactNode
  /** The side column under the live preview. */
  readonly sideEnd: ReactNode
}

interface LookPartProps {
  readonly options: LookDraftOptions
  readonly edits: LookEdits
}

/** The look's cards, in the main column. */
function LookMain({ options, edits, cards }: LookPartProps & { readonly cards: CardState }) {
  const editorState = useLookEditorState(options, edits)
  return (
    <LookEditorProvider value={editorState.editor}>
      <LookCards editorState={editorState} cards={cards} />
    </LookEditorProvider>
  )
}

/** The live preview, in the side column: the same edits over the same look. */
function LookSide({ options, edits }: LookPartProps) {
  return (
    <LookEditorProvider value={useLookEditorState(options, edits).editor}>
      <LookPreview />
    </LookEditorProvider>
  )
}

/** The look and the one under it, once there is a look to edit. */
function readLook(state: StudioLookState | undefined): Pick<LookDraftOptions, 'state' | 'base'> | null {
  const base = state === undefined ? null : workspaceBase(state)
  return state === undefined || base === null ? null : { state, base }
}

/**
 * The page is one tree whether the look has been read or not: only the look's own place changes when it arrives, so
 * the theme part above it, and a question open in it, are never drawn afresh.
 */
export function LookEditorFrame({ section, layer, readOnly, write, cards, themes, sideEnd }: LookEditorFrameProps) {
  const query = useStudioLook()
  const edits = useLookEdits()
  const read = useMemo(() => readLook(query.data), [query.data])
  const locked = readOnly || (layer === 'workspace' && read !== null && !read.state.mayManage)
  const options: LookDraftOptions | null = read && {
    layer, ...read, readOnly: locked, refusedErrors: write.errors, onSave: (draft) => write.save(draft, read.state, read.base),
  }
  const look = options
    ? <LookMain options={options} edits={edits} cards={cards} />
    : <PartState name={LOOK_TITLES[layer]} read={sectionReadOf([query], FAILED_DETAIL)} cards={LOADING_CARDS} />
  return (
    <EditingToneProvider>
      <SectionFrame
        section={section} areas={options ? LOOK_AREAS : undefined} readOnly={locked} read={SECTION_READY}
        main={<><OpenCloseAll cards={cards} />{themes}{look}</>}
        side={<>{options && <LookSide options={options} edits={edits} />}{sideEnd}</>}
      />
    </EditingToneProvider>
  )
}
