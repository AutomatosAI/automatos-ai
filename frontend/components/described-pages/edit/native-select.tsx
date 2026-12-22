'use client'

/**
 * PRD-288 Wave 3 — a plain `<select>` in the theme's tokens, for the editor's short lists of
 * fields and values (a native select reads well on a phone and needs no popup).
 */
import { cn } from '@/lib/utils'

export interface SelectOption {
  readonly value: string
  readonly label: string
}

interface NativeSelectProps {
  readonly label: string
  readonly value: string
  readonly options: readonly SelectOption[]
  readonly onChange: (value: string) => void
  readonly disabled?: boolean
  readonly className?: string
}

export function NativeSelect({ label, value, options, onChange, disabled, className }: NativeSelectProps) {
  return (
    <select
      aria-label={label}
      value={value}
      disabled={disabled}
      onChange={(event) => onChange(event.target.value)}
      className={cn(
        'h-9 w-full rounded-md border border-border bg-background px-2 text-sm text-foreground disabled:cursor-not-allowed disabled:opacity-50',
        className,
      )}
    >
      {options.map((option) => (
        <option key={option.value} value={option.value}>
          {option.label}
        </option>
      ))}
    </select>
  )
}
