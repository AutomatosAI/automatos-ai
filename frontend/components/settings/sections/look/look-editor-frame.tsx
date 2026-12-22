'use client'

/**
 * PRD-301 §4.7 (US-302 to US-304) — the look editor on the section frame, shared by You › Look and Workspace look:
 * the read (GET /api/themes/studio-look), the loading shape and a failed read with Retry (then no form, so a failed
 * read is never saved over a real look), the draft as the section's one Save part, the main column (the head, then
 * with Open all and Close all the presets, in You › Look the person's saved looks, and the four group cards) and the
 * side column (the live preview, and how the layers work with the way to the other section).
 *
 * Every card starts closed, saying what it holds, and comes back as it was left. Look and Workspace look each keep
 * their own memory of it (PRD-315 1.10, 1.13).
 *
 * The editor's state is held above the frame, so the main column and the preview in the side column read one
 * draft; its Save part registers inside the frame's draft. Workspace look is read-only for anyone the server says
 * may not manage it, as well as for a reader (D29).
 */
import { SectionFrame, SideCard } from '@/components/settings/parts/section-frame'
import type { LoadingCards } from '@/components/settings/parts/section-frame'
import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionRead } from '@/components/settings/parts/section-read'
import { OpenCloseAll } from '@/components/settings/parts/settings-card'
import { useCardState } from '@/components/settings/parts/use-card-state'
import { SIDE_TEXT, SectionLink } from '@/components/settings/sections/themes/section-link'
import { useStudioLook } from '@/hooks/use-studio-look'
import type { SettingsSectionId } from '@/lib/settings/sections'
import type { StudioLook, StudioLookError, StudioLookState } from '@/lib/studio-look/contract'
import { workspaceBase } from '@/lib/studio-look/draft'
import type { LookDraft, LookLayer } from '@/lib/studio-look/draft'
import { LOOK_GROUPS } from '@/lib/studio-look/draft-compare'
import { ColoursCard } from './colours-card'
import { EditingToneProvider } from './editing-tone'
import { FAILED_DETAIL, LAYERS_MINE, LAYERS_TITLE, LAYERS_WORKSPACE, MINE_LINK, WORKSPACE_LINK } from './copy'
import { DensityCard } from './density-card'
import { FontsCard } from './fonts-card'
import { LookEditorProvider } from './look-editor'
import { LookHead } from './look-head'
import { LookPreview } from './look-preview'
import { PresetsRow } from './presets-row'
import { SAVED_LOOKS_CARD, SavedLooksRow } from './saved-looks-row'
import { ShapeCard } from './shape-card'
import { LOOK_AREAS, PRESETS_AREA, useLookDraftPart, useLookEditorState } from './use-look-draft'
import type { LookEditorState } from './use-look-draft'

const LOADING_CARDS: LoadingCards = { main: 3, side: 1 }
const CARDS_OF: Readonly<Record<LookLayer, readonly string[]>> = {
  mine: [PRESETS_AREA, SAVED_LOOKS_CARD, ...LOOK_GROUPS],
  workspace: [PRESETS_AREA, ...LOOK_GROUPS],
}
const SECTION_OF: Readonly<Record<LookLayer, SettingsSectionId>> = { mine: 'look', workspace: 'workspace-look' }

/** How a section stores its draft: the person's fields, or the workspace look and its locks. */
export interface LookEditorWrite {
  readonly save: (draft: LookDraft, state: StudioLookState, base: StudioLook) => Promise<void>
  /** The last refusal's errors, field by field. */
  readonly errors: readonly StudioLookError[]
}

function LookMain({ editorState }: { readonly editorState: LookEditorState }) {
  useLookDraftPart(editorState)
  const { layer } = editorState.editor
  const cards = useCardState(CARDS_OF[layer], 'closed', `settings.${SECTION_OF[layer]}`)
  return (
    <div className="flex flex-col gap-4" data-testid={`look-editor-${layer}`}>
      <LookHead />
      <OpenCloseAll cards={cards} />
      <PresetsRow opening={cards.bind(PRESETS_AREA)} />
      {layer === 'mine' && <SavedLooksRow opening={cards.bind(SAVED_LOOKS_CARD)} />}
      <ColoursCard opening={cards.bind('colours')} />
      <FontsCard opening={cards.bind('fonts')} />
      <ShapeCard opening={cards.bind('shape')} />
      <DensityCard opening={cards.bind('density')} />
    </div>
  )
}

function LayersCard({ layer }: { readonly layer: LookLayer }) {
  const mine = layer === 'mine'
  return (
    <SideCard title={LAYERS_TITLE} testId="look-layers">
      <p className={SIDE_TEXT}>{mine ? LAYERS_MINE : LAYERS_WORKSPACE}</p>
      <SectionLink section={mine ? 'workspace-look' : 'look'}>{mine ? WORKSPACE_LINK : MINE_LINK}</SectionLink>
    </SideCard>
  )
}

interface ReadyProps {
  readonly layer: LookLayer
  readonly state: StudioLookState
  readonly base: StudioLook
  readonly readOnly: boolean
  readonly write: LookEditorWrite
  readonly read: SectionRead
}

function ReadyLookEditor({ layer, state, base, readOnly, write, read }: ReadyProps) {
  const editorState = useLookEditorState({
    layer, state, base, readOnly, refusedErrors: write.errors, onSave: (draft) => write.save(draft, state, base),
  })
  return (
    <LookEditorProvider value={editorState.editor}>
      <EditingToneProvider>
        <SectionFrame
          section={SECTION_OF[layer]} areas={LOOK_AREAS} readOnly={readOnly} read={read} loadingCards={LOADING_CARDS}
          main={<LookMain editorState={editorState} />}
          side={<><LookPreview /><LayersCard layer={layer} /></>}
        />
      </EditingToneProvider>
    </LookEditorProvider>
  )
}

export interface LookEditorFrameProps {
  readonly layer: LookLayer
  readonly readOnly: boolean
  readonly write: LookEditorWrite
}

export function LookEditorFrame({ layer, readOnly, write }: LookEditorFrameProps) {
  const query = useStudioLook()
  const read = sectionReadOf([query], FAILED_DETAIL)
  const state = query.data
  const base = state === undefined ? null : workspaceBase(state)
  if (read.state !== 'ready' || state === undefined || base === null) {
    return <SectionFrame section={SECTION_OF[layer]} readOnly={readOnly} read={read} loadingCards={LOADING_CARDS} main={null} />
  }
  const locked = readOnly || (layer === 'workspace' && !state.mayManage)
  return <ReadyLookEditor layer={layer} state={state} base={base} readOnly={locked} write={write} read={read} />
}
