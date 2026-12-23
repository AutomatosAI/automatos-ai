'use client'

/**
 * PRD-300 (US-211, US-212) — the two chips the dashboard pages draw: an outlined chip ("Made by Auto") and the
 * waiting chip ("Waiting for approval", "A change is waiting for approval"). The waiting chip is the `warning` fill
 * under `warning-foreground`, the one use of `warning` the design allows; its words say the state, so nothing rests
 * on the colour.
 */
import type { ReactNode } from 'react'

import { cn } from '@/lib/utils'

const CHIP = 'inline-flex h-[22px] items-center gap-1.5 whitespace-nowrap rounded-full px-2 text-[11.5px] font-medium'

export function OutlineChip({ children, className }: { children: ReactNode; className?: string }) {
  return <span className={cn(CHIP, 'border border-border bg-transparent text-foreground', className)}>{children}</span>
}

export function WaitingChip({ children, className }: { children: ReactNode; className?: string }) {
  return <span className={cn(CHIP, 'self-start border border-transparent bg-warning text-warning-foreground', className)}>{children}</span>
}
