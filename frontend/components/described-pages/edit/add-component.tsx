'use client'

/**
 * PRD-288 Wave 3 (§11.7), on PRD-300's message: "Add to this page": a new list or count of one of the module's record
 * types, a heading or a paragraph, placed at the end of the page. Disabled, with the reason, when
 * the page has no room (§11.4's caps).
 */
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { addPart, addRefusal, type NewComponent } from '@/lib/described-pages/edit/page-tree'
import {
  ADD_BUTTON,
  ADD_HEADING,
  ADD_PLACEHOLDER,
  ADD_TEXT,
  ADD_TO_PAGE,
  addListOption,
  addTilesOption,
} from '@/lib/described-pages/edit/labels'
import type { PageMessage } from '@/lib/dashboards/types'
import type { RecordTypeView } from '@/lib/described-pages/types'

import type { ApplyEdit } from './edit-types'

import { NativeSelect, type SelectOption } from './native-select'

const NOTHING = ''
const LIST_PREFIX = 'list:'
const TILES_PREFIX = 'tiles:'

function optionsFor(types: readonly RecordTypeView[]): readonly SelectOption[] {
  return [
    { value: NOTHING, label: ADD_PLACEHOLDER },
    ...types.map((type) => ({ value: `${LIST_PREFIX}${type.name}`, label: addListOption(type.label) })),
    ...types.map((type) => ({ value: `${TILES_PREFIX}${type.name}`, label: addTilesOption(type.label) })),
    { value: 'heading', label: ADD_HEADING },
    { value: 'text', label: ADD_TEXT },
  ]
}

function specFor(choice: string, types: readonly RecordTypeView[]): NewComponent | null {
  if (choice === 'heading') return { kind: 'Heading' }
  if (choice === 'text') return { kind: 'Text' }
  const prefix = choice.startsWith(LIST_PREFIX) ? LIST_PREFIX : TILES_PREFIX
  const type = types.find((candidate) => `${prefix}${candidate.name}` === choice)
  if (!type) return null
  return prefix === LIST_PREFIX
    ? { kind: 'RecordList', type: type.name, titleField: type.title }
    : { kind: 'Tiles', type: type.name, label: type.label }
}

interface AddComponentProps {
  readonly draft: PageMessage
  readonly types: readonly RecordTypeView[]
  readonly apply: ApplyEdit
}

export function AddComponent({ draft, types, apply }: AddComponentProps) {
  const [choice, setChoice] = useState(NOTHING)
  const refusal = addRefusal(draft)
  const spec = specFor(choice, types)
  const add = () => {
    if (!spec) return
    apply((message) => addPart(message, spec))
    setChoice(NOTHING)
  }
  return (
    <div className="space-y-1" data-testid="page-editor-add">
      <p className="text-xs font-medium text-foreground">{ADD_TO_PAGE}</p>
      <div className="flex gap-2">
        <NativeSelect label={ADD_TO_PAGE} value={choice} options={optionsFor(types)} onChange={setChoice}
          disabled={refusal !== null} />
        <Button size="sm" variant="outline" onClick={add} disabled={refusal !== null || spec === null}>
          {ADD_BUTTON}
        </Button>
      </div>
      {refusal && <p className="text-xs text-muted-foreground">{refusal}</p>}
    </div>
  )
}
