'use client'

import { ChevronDown, ChevronUp } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { StatsBar } from '@/components/shared/stats-bar'
import type { StatItem } from '@/components/shared/stats-bar'
import { useNumbersFold } from '@/components/command-center/use-numbers-fold'

/** The fold button's names say what pressing does (PRD-292 §4.5), the same words as Studio's (numbers-fold.tsx). */
export const HIDE_NUMBERS = 'Hide the numbers'
export const SHOW_NUMBERS = 'Show the numbers'

interface ClassicNumbersProps {
  /** The four workforce numbers: working, agents, queue, needs you. */
  readonly workforce: StatItem[]
  /** The "Is it working?" vitals. */
  readonly vitals: StatItem[]
}

/**
 * PRD-292 §4.5 (US-201, D4) — Classic's two rows of number cards, under one fold. Folded, only the first row stays:
 * the four workforce numbers on one line. Open by default; the choice is the same one Studio keeps, per workspace in
 * this browser (use-numbers-fold.ts), so switching styles keeps it.
 */
export function ClassicNumbers({ workforce, vitals }: ClassicNumbersProps) {
  const { folded, setFolded } = useNumbersFold()
  const Icon = folded ? ChevronDown : ChevronUp
  return (
    <div className="space-y-3">
      <div className="flex justify-end">
        <Button
          variant="ghost"
          size="sm"
          className="min-h-[44px] sm:min-h-0 text-xs text-muted-foreground"
          aria-expanded={!folded}
          onClick={() => setFolded(!folded)}
        >
          <Icon className="w-3.5 h-3.5 mr-1" aria-hidden />
          {folded ? SHOW_NUMBERS : HIDE_NUMBERS}
        </Button>
      </div>
      <StatsBar stats={workforce} className="grid gap-3 md:gap-4" />
      {!folded && <StatsBar stats={vitals} glow={false} className="grid gap-3 md:gap-4 lg:grid-cols-5" />}
    </div>
  )
}
