/**
 * PRD-288 §11.7 — the native select a described page's filters and forms use, with a real
 * `<label htmlFor>` carrying the field's label, styled with theme tokens only (as
 * components/deliverables/brand/brand-kit-locale.tsx does).
 */
import type { ReactNode } from 'react'

import { Label } from '@/components/ui/label'

export const SELECT_CLASS = 'h-9 w-full rounded-md border border-input bg-background px-2 text-sm text-foreground'

export interface SelectOption {
  readonly value: string
  readonly text: string
}

interface NativeSelectProps {
  readonly id: string
  readonly label: string
  readonly value: string
  readonly options: readonly SelectOption[]
  readonly onChange: (value: string) => void
  readonly disabled?: boolean
  readonly hint?: ReactNode
}

export function NativeSelect({ id, label, value, options, onChange, disabled, hint }: NativeSelectProps) {
  return (
    <div className="space-y-1">
      <Label htmlFor={id}>{label}</Label>
      <select id={id} className={SELECT_CLASS} value={value} disabled={disabled} onChange={(event) => onChange(event.target.value)}>
        {options.map((option) => (
          <option key={option.value} value={option.value}>
            {option.text}
          </option>
        ))}
      </select>
      {hint}
    </div>
  )
}
