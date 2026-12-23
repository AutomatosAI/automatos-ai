'use client'

/**
 * PRD-301 §4.2, §4.7 (US-302) — the presets row: a card for each preset, each a small sample of its colours (its
 * Light accent, background, surface and text), its corner and its heading type. Picking one replaces the draft
 * (in Your look, not a group the workspace locked). In Your look the first card is *Workspace look*: the look
 * the workspace set, with nothing of the person's. A reader sees the cards and picks none. Closed, the card names
 * the look the draft is based on. It is the look's first card, so an address that names the look opens it.
 */
import type { CSSProperties } from 'react'

import { FOCUS_RING } from '@/components/shared/fold/chips'
import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import type { StudioFont, StudioLook, StudioPreset, StudioToneColours } from '@/lib/studio-look/contract'
import { APPEARANCE_ANCHORS } from '@/lib/settings/sections'
import { applyPreset, findPreset, presetLook, resetMine } from '@/lib/studio-look/draft'
import { shownColours } from '@/lib/studio-look/draft-colours'
import { sameLook } from '@/lib/studio-look/draft-compare'
import { cn } from '@/lib/utils'
import { PRESETS_LINE, PRESETS_TITLE, TYPE_SAMPLE, WORKSPACE_LOOK_CARD, WORKSPACE_LOOK_CARD_LINE, basedOn } from './copy'
import { useLookEditor } from './look-editor'
import type { LookEditor } from './look-editor'
import { PRESETS_AREA } from './use-look-draft'

/** The sample's tone: a card shows a look's Light colours. */
const SAMPLE_TONE = 'light'
const SWATCH_FIELDS = ['background', 'surface', 'accent', 'text'] as const

const CARD_CLASS = cn(
  'flex w-[168px] shrink-0 flex-col gap-2 rounded-lg border bg-card p-3 text-left text-foreground disabled:cursor-not-allowed',
  FOCUS_RING,
)

function Swatches({ colours }: { readonly colours: StudioToneColours }) {
  return (
    <span className="flex gap-1" aria-hidden="true">
      {SWATCH_FIELDS.map((field) => (
        <span key={field} className="h-5 w-5 rounded-sm border border-border" style={{ backgroundColor: colours[field] }} />
      ))}
    </span>
  )
}

/** A look in small: its Light colours, its corner and its heading type (the presets and the saved looks). */
export function Sample({ look, fonts }: { readonly look: StudioLook; readonly fonts: readonly StudioFont[] }) {
  const colours = shownColours(look.colours)[SAMPLE_TONE]
  const family = fonts.find((font) => font.id === look.fonts.heading)?.family
  const corner: CSSProperties = {
    borderRadius: `${look.shape.radius}px`, borderWidth: `${look.shape.borderWidth}px`,
    borderColor: colours.border, backgroundColor: colours.surface,
  }
  return (
    <span className="flex items-center justify-between gap-2" data-testid="preset-sample">
      <Swatches colours={colours} />
      <span className="flex items-center gap-2">
        <span className="h-6 w-6 border-solid" style={corner} aria-hidden="true" />
        <span className="text-[18px] leading-none" style={{ fontFamily: family, fontWeight: look.fonts.headingWeight }} aria-hidden="true">
          {TYPE_SAMPLE}
        </span>
      </span>
    </span>
  )
}

interface PresetCardProps {
  readonly name: string
  readonly line: string
  readonly look: StudioLook
  readonly chosen: boolean
  readonly disabled: boolean
  readonly onPick: () => void
}

function PresetCard({ name, line, look, chosen, disabled, onPick }: PresetCardProps) {
  const { state } = useLookEditor()
  return (
    <button
      type="button" aria-pressed={chosen} disabled={disabled} onClick={onPick} data-testid="preset-card"
      className={cn(CARD_CLASS, chosen ? 'border-foreground' : 'border-border')}
    >
      <Sample look={look} fonts={state.fonts} />
      <span className="text-[13.5px] font-semibold leading-snug">{name}</span>
      <span className="text-[12px] leading-snug text-muted-foreground">{line}</span>
    </button>
  )
}

/** In Your look, the draft is the workspace look with nothing of the person's on top. */
function isOnWorkspaceLook(editor: Pick<LookEditor, 'layer' | 'draft' | 'base'>): boolean {
  return editor.layer === 'mine' && sameLook(resetMine(editor.draft, editor.base).look, editor.draft.look)
}

function WorkspaceLookCard() {
  const editor = useLookEditor()
  const onWorkspaceLook = isOnWorkspaceLook(editor)
  return (
    <PresetCard
      name={WORKSPACE_LOOK_CARD} line={WORKSPACE_LOOK_CARD_LINE} look={editor.base} chosen={onWorkspaceLook}
      disabled={editor.readOnly} onPick={() => editor.update((now) => resetMine(now, editor.base))}
    />
  )
}

function PickablePreset({ preset }: { readonly preset: StudioPreset }) {
  const editor = useLookEditor()
  const chosen = editor.draft.look.preset === preset.id && !isOnWorkspaceLook(editor)
  return (
    <PresetCard
      name={preset.name} line={preset.sub} look={presetLook(preset)} chosen={chosen} disabled={editor.readOnly}
      onPick={() => editor.update((now) => applyPreset(now, preset))}
    />
  )
}

/** "Workspace look" while nothing of the person's is on top of it, else "Based on <preset>". */
function presetsSummary(editor: LookEditor): string {
  if (isOnWorkspaceLook(editor)) return WORKSPACE_LOOK_CARD
  const { preset } = editor.draft.look
  return basedOn(findPreset(editor.state.presets, preset)?.name ?? preset)
}

export function PresetsRow({ opening }: { readonly opening: CardOpening }) {
  const editor = useLookEditor()
  const { layer, state } = editor
  return (
    <SettingsCard
      title={PRESETS_TITLE} description={PRESETS_LINE} summary={presetsSummary(editor)}
      unsaved={editor.unsaved.includes(PRESETS_AREA)} id={APPEARANCE_ANCHORS.look} testId="look-presets" {...opening}
    >
      <div className="flex gap-3 overflow-x-auto py-3" role="group" aria-label={PRESETS_TITLE}>
        {layer === 'mine' && <WorkspaceLookCard />}
        {state.presets.map((preset) => <PickablePreset key={preset.id} preset={preset} />)}
      </div>
    </SettingsCard>
  )
}
