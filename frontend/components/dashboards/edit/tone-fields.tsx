'use client'

/**
 * PRD-300 US-230 (D22, decided by the owner, 11 Dec 2026) — a list's "Status colours" in the editor: one row for each
 * status word the list colours, its word in a text field (changed when the person leaves it or presses Enter) and its
 * colour as a choice of Good, Needs attention or Bad, with a button that removes the row; then a row that adds a word
 * with its colour. Every change is one of Data's edits (@/lib/dashboards/tone-edit); a refusal (a word that shows
 * nothing, a word already listed, more than 12) is the list's sentence to say, and nothing changes: a row shows again
 * the word the list holds, and a word typed to add stays in its field.
 */
import { useState, type KeyboardEvent } from 'react'
import { X } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { NativeSelect, type SelectOption } from '@/components/described-pages/edit/native-select'
import { STATUS_TONES, STATUS_WORD_MAX, type StatusTone } from '@/lib/a2ui/limits'
import {
  ADD_TONE,
  NEW_STATUS_TONE,
  NEW_STATUS_WORD,
  NO_TONES,
  TONES_FIELD,
  TONE_WORDS,
  removeTone,
  statusToneField,
  statusWordField,
} from '@/lib/dashboards/labels'
import { isStatusTone, tonesOf, type ToneEntry } from '@/lib/dashboards/status-tones'
import { addStatusTone, removeStatusTone, setStatusTone, setStatusWord } from '@/lib/dashboards/tone-edit'
import type { PageComponent } from '@/lib/dashboards/types'

import type { Edit } from './use-dashboard-editor'

const ENTER = 'Enter'
const FIRST_TONE: StatusTone = 'good'
const TONE_OPTIONS: readonly SelectOption[] = STATUS_TONES.map((tone) => ({ value: tone, label: TONE_WORDS[tone] }))

interface ToneFieldsProps {
  readonly component: PageComponent
  readonly apply: (edit: Edit) => void
}

function blurOnEnter(event: KeyboardEvent<HTMLInputElement>) {
  if (event.key === ENTER) event.currentTarget.blur()
}

function ToneRow({ id, index, entry, apply }: { id: string; index: number; entry: ToneEntry; apply: (edit: Edit) => void }) {
  const [word, setWord] = useState(entry.status)
  const row = index + 1
  // A change that is taken gives the row a new key, so a new row shows the saved word. A change that is refused, or
  // one that differs only by the spaces around the word, leaves this row in place: it shows again what the list holds.
  const commit = () => {
    if (word === entry.status) return
    apply((doc) => setStatusWord(doc, id, index, word))
    setWord(entry.status)
  }
  return (
    <div className="flex items-center gap-2" data-testid={`tone-row-${row}`}>
      <Input aria-label={statusWordField(row)} value={word} maxLength={STATUS_WORD_MAX} className="h-8 min-w-0 flex-1 text-[13px]"
        onChange={(event) => setWord(event.target.value)} onBlur={commit} onKeyDown={blurOnEnter} />
      <NativeSelect label={statusToneField(row)} value={entry.tone} options={TONE_OPTIONS} className="h-8 w-[150px] flex-none"
        onChange={(value) => {
          if (isStatusTone(value)) apply((doc) => setStatusTone(doc, id, index, value))
        }} />
      <Button type="button" variant="ghost" size="sm" className="h-8 w-8 flex-none p-0" aria-label={removeTone(entry.status)}
        onClick={() => apply((doc) => removeStatusTone(doc, id, index))}>
        <X aria-hidden className="h-3.5 w-3.5" />
      </Button>
    </div>
  )
}

function AddTone({ id, count, apply }: { id: string; count: number; apply: (edit: Edit) => void }) {
  const [word, setWord] = useState('')
  const [tone, setTone] = useState<StatusTone>(FIRST_TONE)
  const [counted, setCounted] = useState(count)
  // The typed word goes once the list holds one more word: a word that was refused stays in the field to be put right.
  if (count !== counted) {
    setCounted(count)
    if (count > counted) setWord('')
  }
  const add = () => apply((doc) => addStatusTone(doc, id, word, tone))
  return (
    <div className="flex flex-wrap items-center gap-2" data-testid="tone-add">
      <Input aria-label={NEW_STATUS_WORD} placeholder={NEW_STATUS_WORD} value={word} maxLength={STATUS_WORD_MAX}
        className="h-8 min-w-[140px] flex-1 text-[13px]" onChange={(event) => setWord(event.target.value)} />
      <NativeSelect label={NEW_STATUS_TONE} value={tone} options={TONE_OPTIONS} className="h-8 w-[150px] flex-none"
        onChange={(value) => {
          if (isStatusTone(value)) setTone(value)
        }} />
      <Button type="button" variant="outline" size="sm" className="h-8" onClick={add}>
        {ADD_TONE}
      </Button>
    </div>
  )
}

export function ToneFields({ component, apply }: ToneFieldsProps) {
  const id = component.id
  const tones = tonesOf(component.tones)
  return (
    <fieldset className="flex min-w-0 flex-col gap-2 sm:col-span-2" data-testid="tone-fields">
      <legend className="mb-1.5 block text-[12px] font-semibold text-foreground">{TONES_FIELD}</legend>
      {tones.length === 0 ? (
        <p className="text-[12.5px] text-muted-foreground">{NO_TONES}</p>
      ) : (
        <div className="flex flex-col gap-1.5">
          {tones.map((entry, index) => (
            <ToneRow key={`${index}:${entry.status}:${entry.tone}`} id={id} index={index} entry={entry} apply={apply} />
          ))}
        </div>
      )}
      <AddTone id={id} count={tones.length} apply={apply} />
    </fieldset>
  )
}
