'use client'

/**
 * PRD-300 §5.13 (US-215, US-232) — "Add to this dashboard": a heading, a paragraph of text, a row of two, three or
 * four, or a section with its title, placed at the end by Data's edits (a new row holds paragraphs and a new section
 * one paragraph: a tile needs a source, and only Auto gives one). Inside a section ("Add to this section") the same
 * choices but a section: a section never holds another. The page editor's plain select; a section's title is asked
 * beside it. An add that is refused says why in the list's sentence, and nothing changes.
 */
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { NativeSelect, type SelectOption } from '@/components/described-pages/edit/native-select'
import { SECTION_TITLE_MAX } from '@/lib/a2ui/limits'
import { addHeading, addParagraph, addRow, type NewPart } from '@/lib/dashboards/edit'
import {
  ADD_BUTTON,
  ADD_HEADING,
  ADD_PLACEHOLDER,
  ADD_SECTION,
  ADD_TEXT,
  ADD_TO_DASHBOARD,
  ADD_TO_SECTION,
  NEW_SECTION_TITLE,
  TITLE_FIELD,
  addRow as addRowWords,
} from '@/lib/dashboards/labels'
import { addSection, addToSection } from '@/lib/dashboards/section-edit'

import { Field } from './field-controls'
import type { Edit } from './use-dashboard-editor'

const NOTHING = ''
const SECTION_CHOICE = 'section'

/** What each choice adds, as a part kind of Data's edits. */
const KINDS: Readonly<Partial<Record<string, NewPart>>> = { heading: 'heading', text: 'text', row_2: 2, row_3: 3, row_4: 4 }

const PART_OPTIONS: readonly SelectOption[] = [
  { value: NOTHING, label: ADD_PLACEHOLDER },
  { value: 'heading', label: ADD_HEADING },
  { value: 'text', label: ADD_TEXT },
  ...([2, 3, 4] as const).map((size) => ({ value: `row_${size}`, label: addRowWords(size) })),
]

/** At the end of the dashboard. */
function onDashboard(kind: NewPart): Edit {
  if (kind === 'heading') return addHeading
  if (kind === 'text') return addParagraph
  return (message) => addRow(message, kind)
}

/** The edit a choice makes: at the end of the dashboard, or of the section `into`. */
function editOf(choice: string, title: string, into: string | undefined): Edit | undefined {
  if (choice === SECTION_CHOICE && into === undefined) return (message) => addSection(message, title)
  const kind = KINDS[choice]
  if (kind === undefined) return undefined
  return into === undefined ? onDashboard(kind) : (message) => addToSection(message, into, kind)
}

export interface AddPartProps {
  readonly apply: (edit: Edit) => void
  /** The section to add to; the dashboard itself when not given. */
  readonly into?: string
}

export function AddPart({ apply, into }: AddPartProps) {
  const [choice, setChoice] = useState(NOTHING)
  const [title, setTitle] = useState(NEW_SECTION_TITLE)
  const label = into === undefined ? ADD_TO_DASHBOARD : ADD_TO_SECTION
  const options = into === undefined ? [...PART_OPTIONS, { value: SECTION_CHOICE, label: ADD_SECTION }] : PART_OPTIONS
  const edit = editOf(choice, title, into)
  const add = () => {
    if (edit === undefined) return
    apply(edit)
    setChoice(NOTHING)
    setTitle(NEW_SECTION_TITLE)
  }
  return (
    <div className="flex flex-wrap items-end gap-2" data-testid={into === undefined ? 'editor-add' : `section-add-${into}`}>
      <div className="min-w-0 flex-1">
        <span className="mb-1.5 block text-[12px] font-semibold text-foreground">{label}</span>
        <NativeSelect label={label} value={choice} options={options} onChange={setChoice} />
      </div>
      {choice === SECTION_CHOICE && (
        <div className="min-w-[160px] flex-1">
          <Field label={TITLE_FIELD}>
            <Input aria-label={TITLE_FIELD} value={title} maxLength={SECTION_TITLE_MAX} className="text-[13px]"
              onChange={(event) => setTitle(event.target.value)} />
          </Field>
        </div>
      )}
      <Button type="button" variant="outline" onClick={add} disabled={edit === undefined}>
        {ADD_BUTTON}
      </Button>
    </div>
  )
}
