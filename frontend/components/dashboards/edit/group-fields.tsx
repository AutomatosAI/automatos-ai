'use client'

/**
 * PRD-300 US-231 — the field of a figure against its target in its "More" (a section's title is changed by clicking
 * it, and what goes inside it is ./add-part.tsx):
 * - a figure against its target: the target, a number typed and kept in the page as the number `of` (D21). Text that
 *   is not a plain number is handed on as no number, so Data's edit refuses it with its sentence. A target that comes
 *   from a source says so; a number typed replaces it.
 */
import { setTarget } from '@/lib/dashboards/edit'
import { TARGET_FIELD, TARGET_FROM_SOURCE } from '@/lib/dashboards/labels'
import type { PageComponent } from '@/lib/dashboards/types'

import { PLAIN_NUMBER } from '../tiles/progress-data'
import { CommitText } from './field-controls'
import type { Edit } from './use-dashboard-editor'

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
