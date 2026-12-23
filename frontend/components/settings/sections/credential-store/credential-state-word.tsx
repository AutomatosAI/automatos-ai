'use client'

/** PRD-293 US-407 — a credential's state as the list shape draws a state: a dot and the word. */
import { cn } from '@/lib/utils'

import { stateOf, type CredentialRow } from './credential-model'

const DOT_TONES = { good: 'bg-success', bad: 'bg-destructive', quiet: 'bg-muted-foreground' } as const

export function CredentialStateWord({ row }: { readonly row: Pick<CredentialRow, 'expires_at' | 'test_status'> }) {
  const state = stateOf(row)
  return (
    <span data-testid="credential-state" className="inline-flex items-center gap-1.5 whitespace-nowrap text-[12.5px] font-medium text-foreground">
      <span aria-hidden="true" className={cn('h-[7px] w-[7px] rounded-full', DOT_TONES[state.tone])} />
      {state.word}
    </span>
  )
}
