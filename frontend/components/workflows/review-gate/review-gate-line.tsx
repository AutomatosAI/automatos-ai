'use client'

import { RotateCcw } from 'lucide-react'
import { cn } from '@/lib/utils'
import { gateSummary } from './gate-rules'
import type { ReviewGate } from './types'

/** PRD-298: a step's review gate in one line, where a Playbook's steps are listed read-only. */
export function ReviewGateLine({ gate, className }: { gate?: ReviewGate | null; className?: string }) {
  if (!gate) return null
  return (
    <div className={cn('text-xs text-muted-foreground flex items-center gap-1', className)}>
      <RotateCcw className="w-3 h-3 flex-shrink-0" />
      <span>{gateSummary(gate)}</span>
    </div>
  )
}
