'use client'

/**
 * PRD-301 §4.7 (US-304) — the head of the look editor: "Based on <preset>", the *Edited* mark while the look
 * differs from that preset, and the one reset: *Reset* in You › Look (back to the workspace look: no fields of
 * the person's) and *Reset to preset* in Workspace look (the preset as it ships). A reset changes the draft only;
 * Save stores it. A reader gets no reset. You › Look also has *Save as…*, which names the look as it is now and
 * adds it to the person's saved looks (US-304).
 */
import { StateChip, OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { Button } from '@/components/ui/button'
import { findPreset, isEdited, resetMine, resetToPreset } from '@/lib/studio-look/draft'
import { sameLook } from '@/lib/studio-look/draft-compare'
import { EDITED, RESET, RESET_HELP, RESET_TO_PRESET, RESET_TO_PRESET_HELP, basedOn } from './copy'
import { useLookEditor } from './look-editor'
import { SaveAsButton } from './save-as'

function ResetButton() {
  const editor = useLookEditor()
  const { draft, base, state, layer } = editor
  const mine = layer === 'mine'
  const nothingToReset = mine ? sameLook(resetMine(draft, base).look, draft.look) : !isEdited(draft.look, state.presets)
  return (
    <Button
      type="button" variant="outline" className={OUTLINE_BUTTON} disabled={nothingToReset}
      title={mine ? RESET_HELP : RESET_TO_PRESET_HELP} data-testid="look-reset"
      onClick={() => editor.update((now) => (mine ? resetMine(now, base) : resetToPreset(now, state.presets)))}
    >
      {mine ? RESET : RESET_TO_PRESET}
    </Button>
  )
}

export function LookHead() {
  const { draft, state, readOnly, layer } = useLookEditor()
  const preset = findPreset(state.presets, draft.look.preset)
  const edited = isEdited(draft.look, state.presets)
  return (
    <div className="flex flex-wrap items-center gap-3" data-testid="look-head">
      <p className="m-0 text-[15px] font-semibold text-foreground" data-testid="look-based-on">
        {basedOn(preset?.name ?? draft.look.preset)}
      </p>
      {edited && <StateChip tone="warning" testId="look-edited">{EDITED}</StateChip>}
      <span className="flex-1" aria-hidden="true" />
      {!readOnly && layer === 'mine' && <SaveAsButton />}
      {!readOnly && <ResetButton />}
    </div>
  )
}
