'use client'

/**
 * PRD-300 §5.13 (US-215) — "Add to this dashboard": a heading, a paragraph of text, or a row of two, three or four,
 * placed at the end by Data's edits (a new row holds paragraphs: a tile needs a source, and only Auto gives one). The
 * page editor's plain select. An add that is refused says why in the list's sentence, and nothing changes.
 */
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { NativeSelect, type SelectOption } from '@/components/described-pages/edit/native-select'
import { addHeading, addParagraph, addRow } from '@/lib/dashboards/edit'
import {
  ADD_BUTTON,
  ADD_HEADING,
  ADD_PLACEHOLDER,
  ADD_TEXT,
  ADD_TO_DASHBOARD,
  addRow as addRowWords,
} from '@/lib/dashboards/labels'

import type { Edit } from './use-dashboard-editor'

const NOTHING = ''
const ROW_SIZES = [2, 3, 4] as const

const ADDS: Readonly<Partial<Record<string, Edit>>> = {
  heading: addHeading,
  text: addParagraph,
  row_2: (message) => addRow(message, 2),
  row_3: (message) => addRow(message, 3),
  row_4: (message) => addRow(message, 4),
}

const OPTIONS: readonly SelectOption[] = [
  { value: NOTHING, label: ADD_PLACEHOLDER },
  { value: 'heading', label: ADD_HEADING },
  { value: 'text', label: ADD_TEXT },
  ...ROW_SIZES.map((size) => ({ value: `row_${size}`, label: addRowWords(size) })),
]

export function AddPart({ apply }: { apply: (edit: Edit) => void }) {
  const [choice, setChoice] = useState(NOTHING)
  const edit = ADDS[choice]
  const add = () => {
    if (edit === undefined) return
    apply(edit)
    setChoice(NOTHING)
  }
  return (
    <div className="flex items-end gap-2" data-testid="editor-add">
      <div className="min-w-0 flex-1">
        <span className="mb-1.5 block text-[12px] font-semibold text-foreground">{ADD_TO_DASHBOARD}</span>
        <NativeSelect label={ADD_TO_DASHBOARD} value={choice} options={OPTIONS} onChange={setChoice} />
      </div>
      <Button type="button" variant="outline" onClick={add} disabled={edit === undefined}>
        {ADD_BUTTON}
      </Button>
    </div>
  )
}
