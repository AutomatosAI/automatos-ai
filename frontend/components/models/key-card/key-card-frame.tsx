'use client'

/**
 * PRD-287 §4.8 (D12) — the key card's frame, its header, and the one-line card it becomes when there is no form to
 * show (the provider has a key that works, the person may not add one, or the install keeps keys to itself).
 */
import type { ReactNode } from 'react'
import { KeyRound, Sparkles, X } from 'lucide-react'

import { cn } from '@/lib/utils'
import { MAYBE_LATER } from './key-card-copy'

const FRAME_CLASS = 'max-w-md space-y-3 rounded-xl border border-primary/20 bg-card/50 p-4 backdrop-blur'

export interface KeyCardFrameProps {
  testId: string
  /** The provider the card is for, when it is told one. */
  provider?: string
  /** What the card shows: `form`, or the notice's kind. */
  state: string
  className?: string
  children: ReactNode
}

export function KeyCardFrame({ testId, provider, state, className, children }: KeyCardFrameProps) {
  return (
    <div data-testid={testId} data-provider={provider} data-state={state} className={cn(FRAME_CLASS, className)}>
      {children}
    </div>
  )
}

export interface KeyCardHeaderProps {
  title: string
  /** Onboarding's framing ("Keep Auto running") draws the spark; a card for one provider draws the key. */
  framing: 'power-up' | 'provider'
  /** Draws the close button ("Maybe later"); none when undefined. */
  onDismiss?: () => void
  testIdPrefix: string
}

export function KeyCardHeader({ title, framing, onDismiss, testIdPrefix }: KeyCardHeaderProps) {
  const Icon = framing === 'power-up' ? Sparkles : KeyRound
  return (
    <div className="flex items-start justify-between gap-3">
      <div className="flex items-center gap-2">
        <Icon className="h-4 w-4 shrink-0 text-primary" aria-hidden="true" />
        <span className="text-sm font-medium text-foreground">{title}</span>
      </div>
      {onDismiss && (
        <button
          type="button"
          onClick={onDismiss}
          data-testid={`${testIdPrefix}-dismiss`}
          className="p-0.5 text-muted-foreground transition-colors hover:text-foreground"
          aria-label={MAYBE_LATER}
        >
          <X className="h-3.5 w-3.5" aria-hidden="true" />
        </button>
      )}
    </div>
  )
}

export interface KeyCardNoticeProps {
  testIdPrefix: string
  provider: string
  /** Which notice: `works`, `ask`, `install` or `checking`. */
  kind: string
  title: string
  line: string
}

/** The card with one line and no form. */
export function KeyCardNotice({ testIdPrefix, provider, kind, title, line }: KeyCardNoticeProps) {
  return (
    <KeyCardFrame testId={`${testIdPrefix}-card`} provider={provider} state={kind}>
      <KeyCardHeader title={title} framing="provider" testIdPrefix={testIdPrefix} />
      <p role="status" className="text-sm text-muted-foreground" data-testid={`${testIdPrefix}-notice`}>
        {line}
      </p>
    </KeyCardFrame>
  )
}
