'use client'

/**
 * PRD-301 §4.5, §4.7 (US-302) — one colour of one tone: a native colour picker and a hex field side by side, and
 * under them every pair this colour fails (the check's, and the server's for a draft it refused): the pair's
 * words, its ratio against what it needs, and **Fix**, which moves the colour to the nearest one that reads
 * (`readableFix`). The hex field takes `#abc`, `abc` or `#aabbcc`; until what is typed is a colour it says so
 * and changes nothing. Read-only, the hex as words, with the failing pairs still listed.
 */
import { useEffect, useState } from 'react'

import { OUTLINE_BUTTON } from '@/components/shared/fold/chips'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import type { StudioColourField, StudioLookError, StudioTone } from '@/lib/studio-look/contract'
import { setColour } from '@/lib/studio-look/draft'
import { errorsAt, fixOf, normaliseHex, shownColours } from '@/lib/studio-look/draft-colours'
import { COLOUR_LABELS, FIX, HEX_INVALID, fixLabel, hexLabel, pickerLabel, ratioLine } from './copy'
import { useLookEditor } from './look-editor'

const PICKER_CLASS = 'h-9 w-11 cursor-pointer rounded-md border border-border bg-background p-0.5 disabled:cursor-not-allowed'
const HEX_CLASS = 'h-9 w-28 rounded-lg font-mono text-[13px]'

interface PairLineProps {
  readonly error: StudioLookError
  readonly tone: StudioTone
  readonly field: StudioColourField
  readonly canFix: boolean
}

function PairLine({ error, tone, field, canFix }: PairLineProps) {
  const editor = useLookEditor()
  const fix = canFix ? fixOf(error, editor.draft.look.colours) : null
  return (
    <div role="alert" className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[12.5px] leading-normal" data-testid="look-pair-failing">
      <span className="text-destructive">{error.message}</span>
      {error.pair && <span className="font-mono text-muted-foreground">{ratioLine(error.pair.ratio, error.pair.needed)}</span>}
      {fix && (
        <Button
          type="button" variant="outline" className={OUTLINE_BUTTON} aria-label={fixLabel(field, tone)}
          onClick={() => editor.update((now) => setColour(now, fix.tone, fix.field, fix.value))}
        >
          {FIX}
        </Button>
      )}
    </div>
  )
}

/** What the hex box holds: the person's own typing while it names the colour set (`#1a2` on the way to `#1a2b3c`). */
function useHexText(value: string) {
  const [text, setText] = useState(value)
  useEffect(() => setText((typed) => (normaliseHex(typed) === value ? typed : value)), [value])
  return { text, setText, valid: normaliseHex(text) !== null }
}

export interface ColourFieldProps {
  readonly tone: StudioTone
  readonly field: StudioColourField
  readonly readOnly: boolean
}

export function ColourField({ tone, field, readOnly }: ColourFieldProps) {
  const editor = useLookEditor()
  const value = shownColours(editor.draft.look.colours)[tone][field]
  const hex = useHexText(value)
  const failing = errorsAt(editor.errors, tone, field)
  const set = (next: string) => editor.update((now) => setColour(now, tone, field, next))
  const typed = (text: string) => {
    hex.setText(text)
    const colour = normaliseHex(text)
    if (colour !== null && colour !== value) set(colour)
  }
  return (
    <SettingRow
      label={COLOUR_LABELS[field]} readOnly={readOnly} value={value} testId={`look-colour-${tone}-${field}`}
      control={(ids) => (
        <>
          <input
            type="color" aria-label={pickerLabel(field, tone)} className={PICKER_CLASS} value={value}
            onChange={(event) => set(event.target.value)}
          />
          <Input
            id={ids.controlId} aria-label={hexLabel(field, tone)} aria-invalid={!hex.valid} className={HEX_CLASS}
            value={hex.text} spellCheck={false} onChange={(event) => typed(event.target.value)}
          />
        </>
      )}
    >
      {!readOnly && !hex.valid && <p role="alert" className="m-0 text-[12.5px] text-destructive">{HEX_INVALID}</p>}
      {failing.map((error, index) => (
        <PairLine key={`${error.code}-${error.path}-${index}`} error={error} tone={tone} field={field} canFix={!readOnly} />
      ))}
    </SettingRow>
  )
}
