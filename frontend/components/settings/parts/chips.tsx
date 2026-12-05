'use client'

/**
 * PRD-293 §4.5, §4.6 — the small marks on a row or a card, and the looks every part shares (focus, touch size,
 * buttons). A chip's colour is a tint behind normal text, never the text's colour; the word says the state. Reset
 * is a text button beside the chip.
 */
import type { ReactNode } from 'react'

import { cn } from '@/lib/utils'
import { CHANGED, RESET, UNSAVED, resetLabel } from './parts-copy'

/** Keyboard focus, the same on every part. */
export const FOCUS_RING = 'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background'

/** On a touch screen a control is at least 44 px high. */
export const TOUCH_TARGET = '[@media(pointer:coarse)]:min-h-[44px]'

/** A part's button: 34 px, the page's radius. Laid over the `Button` primitive's own classes. */
export const PART_BUTTON = cn('h-[34px] rounded-lg px-3.5 text-[13px]', TOUCH_TARGET)
/** A quiet button: a card's fill and the border token. */
export const OUTLINE_BUTTON = cn(PART_BUTTON, 'border-border bg-card backdrop-blur-none supports-[backdrop-filter]:bg-card')
/** A quiet button for an action that removes or resets: the destructive token on its text and border. */
export const DESTRUCTIVE_OUTLINE_BUTTON = cn(OUTLINE_BUTTON, 'border-destructive/55 text-destructive hover:text-destructive')

export type ChipTone ='resting' | 'warning' | 'info'

const CHIP_TONES: Readonly<Record<ChipTone, string>> = {
  resting: 'border-border bg-secondary',
  warning: 'border-warning/80 bg-warning/30',
  info: 'border-info/50 bg-info/15',
}

export interface StateChipProps {
  readonly tone: ChipTone
  readonly children: ReactNode
  readonly testId?: string
}

/** A word in a rounded chip, its tone a tint behind it. */
export function StateChip({ tone, children, testId }: StateChipProps) {
  return (
    <span
      data-testid={testId}
      data-tone={tone}
      className={cn(
        'inline-flex h-[22px] items-center gap-1.5 whitespace-nowrap rounded-full border px-2 text-[11.5px] font-medium leading-none text-foreground',
        CHIP_TONES[tone],
      )}
    >
      {children}
    </span>
  )
}

export interface ResetLinkProps {
  /** The row's label, so a screen reader hears which row it resets. */
  readonly label: string
  readonly onReset: () => void
  readonly disabled?: boolean
}

/** "Reset", as a text button. */
export function ResetLink({ label, onReset, disabled }: ResetLinkProps) {
  return (
    <button
      type="button"
      aria-label={resetLabel(label)}
      disabled={disabled}
      onClick={onReset}
      className={cn(
        'rounded-sm text-[12.5px] font-medium leading-tight text-foreground underline underline-offset-[3px] hover:text-muted-foreground disabled:cursor-not-allowed disabled:opacity-50',
        FOCUS_RING,
        TOUCH_TARGET,
      )}
    >
      {RESET}
    </button>
  )
}

export interface ChangedMarkProps {
  readonly label: string
  /** Puts the row back to its default. Absent (a reader's view): the chip alone. */
  readonly onReset?: () => void
}

/** The value is not the default: "Changed", and Reset for that row. */
export function ChangedMark({ label, onReset }: ChangedMarkProps) {
  return (
    <>
      <StateChip tone="warning" testId="changed-chip">{CHANGED}</StateChip>
      {onReset && <ResetLink label={label} onReset={onReset} />}
    </>
  )
}

/** The card holds edits not yet saved. */
export function UnsavedChip() {
  return <StateChip tone="warning" testId="unsaved-chip">{UNSAVED}</StateChip>
}
