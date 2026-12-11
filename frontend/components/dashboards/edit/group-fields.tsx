'use client'

/**
 * PRD-300 US-231, US-232 — the fields of the two parts Wave 2b adds that a manager changes by hand beyond a tile's
 * label:
 * - a section: its title, and "Add to this section" (a heading, a paragraph or a row, never a section);
 * - a figure against its target: the target, a number typed and kept in the page as the number `of` (D21). Text that
 *   is not a plain number is handed on as no number, so Data's edit refuses it with its sentence. A target that comes
 *   from a source says so; a number typed replaces it.
 */
import { SECTION_TITLE_MAX } from '@/lib/a2ui/limits'
import { setTarget } from '@/lib/dashboards/edit'
import { TARGET_FIELD, TARGET_FROM_SOURCE, TITLE_FIELD } from '@/lib/dashboards/labels'
import { setSectionTitle } from '@/lib/dashboards/section-edit'
import type { PageComponent } from '@/lib/dashboards/types'
import { isString } from '@/lib/described-pages/guards'

import { AddPart } from './add-part'
import { CommitText } from './field-controls'
import type { Edit } from './use-dashboard-editor'

/** A plain number as a person types one: digits, a point, a sign. No thousands separator, no unit. */
const PLAIN_NUMBER = /^-?\d+(\.\d+)?$/
/** Room in the field for a target's figures. */
const TARGET_CHARACTERS = 24

/** The number typed, or NaN for anything that is not one. */
export function typedNumber(text: string): number {
  const trimmed = text.trim()
  return PLAIN_NUMBER.test(trimmed) ? Number(trimmed) : Number.NaN
}

interface FieldsProps {
  readonly component: PageComponent
  readonly apply: (edit: Edit) => void
}

export function SectionFields({ component, apply }: FieldsProps) {
  const id = component.id
  const title = isString(component.title) ? component.title : ''
  return (
    <div className="flex flex-col gap-2.5" data-testid="section-fields">
      <CommitText key={`${id}:${title}`} label={TITLE_FIELD} value={title} maxLength={SECTION_TITLE_MAX}
        onCommit={(value) => apply((doc) => setSectionTitle(doc, id, value))} />
      <AddPart apply={apply} into={id} />
    </div>
  )
}

export function TargetField({ component, apply }: FieldsProps) {
  const id = component.id
  const written = typeof component.of === 'number' ? String(component.of) : ''
  return (
    <div className="min-w-0">
      <CommitText key={`${id}:${written}`} label={TARGET_FIELD} value={written} maxLength={TARGET_CHARACTERS} numeric
        onCommit={(value) => apply((doc) => setTarget(doc, id, typedNumber(value)))} />
      {typeof component.of !== 'number' && (
        <p className="mt-1 font-mono text-[10.5px] leading-normal text-muted-foreground" data-testid="target-from-source">
          {TARGET_FROM_SOURCE}
        </p>
      )}
    </div>
  )
}
