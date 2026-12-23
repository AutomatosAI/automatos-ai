'use client'

/**
 * PRD-301 §4.1, §4.5, §4.7 (US-302) — Colours: a Light/Dark switch for the tone being edited, its five colours,
 * the contrast result of the whole look (every pair reads, or how many do not), and *Make the other tone from
 * this one* (OTHER_TONE_RULE: swap ground and ink, then mix), whose result is checked like any pick. While the
 * look's colours are Studio's own (the *Studio* preset), the fields show them, and the first change starts from
 * them. Closed, the card says the tone, and how many pairs do not read while any does not: Save is off then.
 */
import { OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { SettingRow } from '@/components/settings/parts/setting-row'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { Choice } from '@/components/settings/sections/auto/controls'
import { Button } from '@/components/ui/button'
import { STUDIO_COLOUR_FIELDS, STUDIO_TONES } from '@/lib/studio-look/contract'
import type { StudioTone } from '@/lib/studio-look/contract'
import { makeOtherTone } from '@/lib/studio-look/draft'
import { colourPlaceOf } from '@/lib/studio-look/draft-colours'
import {
  EDITING_TONE, EVERY_PAIR_READS, OTHER_TONE_HELP, STUDIO_OWN_COLOURS_LINE, TONE_LABELS, otherToneLabel, pairsFail,
} from './copy'
import { ColourField } from './colour-field'
import { useEditingTone } from './editing-tone'
import { GroupCard } from './group-card'
import { isGroupReadOnly, useLookEditor } from './look-editor'

const TONE_OPTIONS = STUDIO_TONES.map((tone) => ({ value: tone, label: TONE_LABELS[tone] }))

/** How many of the look's colour pairs do not read. */
function useFailingPairs(): number {
  return useLookEditor().errors.filter((error) => colourPlaceOf(error.path) !== null).length
}

function ContrastSummary() {
  const failing = useFailingPairs()
  return (
    <p role="status" data-testid="look-contrast-summary"
      className={failing > 0 ? 'm-0 py-3 text-[13px] text-destructive' : 'm-0 py-3 text-[13px] text-muted-foreground'}>
      {failing > 0 ? pairsFail(failing) : EVERY_PAIR_READS}
    </p>
  )
}

function OtherToneButton({ tone }: { readonly tone: StudioTone }) {
  const editor = useLookEditor()
  return (
    <div className="flex flex-col gap-1 py-3">
      <div>
        <Button
          type="button" variant="outline" className={OUTLINE_BUTTON} data-testid="look-other-tone"
          onClick={() => editor.update((now) => makeOtherTone(now, tone))}
        >
          {otherToneLabel(tone)}
        </Button>
      </div>
      <p className="m-0 max-w-[56ch] text-[12.5px] leading-normal text-muted-foreground">{OTHER_TONE_HELP}</p>
    </div>
  )
}

export function ColoursCard({ opening }: { readonly opening: CardOpening }) {
  const editor = useLookEditor()
  const { tone, setTone } = useEditingTone()
  const readOnly = isGroupReadOnly(editor, 'colours')
  const failing = useFailingPairs()
  const summary = failing > 0 ? `${TONE_LABELS[tone]}. ${pairsFail(failing)}` : TONE_LABELS[tone]
  return (
    <GroupCard group="colours" opening={opening} summary={summary}>
      <SettingRow
        label={EDITING_TONE} testId="look-colours-tone"
        control={(ids) => <Choice ids={ids} options={TONE_OPTIONS} value={tone} onChange={(next) => setTone(next as StudioTone)} />}
      />
      {editor.draft.look.colours === null && (
        <p className="m-0 py-3 text-[13px] text-muted-foreground" data-testid="look-studio-own">{STUDIO_OWN_COLOURS_LINE}</p>
      )}
      {STUDIO_COLOUR_FIELDS.map((field) => <ColourField key={`${tone}-${field}`} tone={tone} field={field} readOnly={readOnly} />)}
      <ContrastSummary />
      {!readOnly && <OtherToneButton tone={tone} />}
    </GroupCard>
  )
}
