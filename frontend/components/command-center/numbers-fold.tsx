'use client'

/**
 * PRD-292 §4.5 (US-201, D4, D15) — the Command Center's numbers, and the control that folds them. Folded, one line
 * says the few that ask for something (numbers-line.tsx). Open, both strips show: the workforce strip and the "is it
 * working?" strip. Folded by default (PRD-315 4.9), so the work comes first; the choice is kept in this browser for
 * this workspace (use-numbers-fold.ts).
 *
 * §4.9: the cards follow the page's period where they can and name their own window where they do not; on a section
 * that draws no period select, every card names its window.
 */
import { ChevronDown, ChevronUp } from 'lucide-react'

import { periodShownOn, type CommandCenterPeriod } from '@/lib/command-center/period'

import { IsItWorkingStrip } from './is-it-working-strip'
import type { CardFrame } from './number-card'
import { NumbersLine } from './numbers-line'
import { StatsStrip } from './stats-strip'
import { useCommandCenterSection } from './use-command-center-address'
import { useNumbersFold } from './use-numbers-fold'

export const HIDE_NUMBERS = 'Hide the numbers'
export const SHOW_NUMBERS = 'Show the numbers'

function FoldButton({ folded, onPress }: { folded: boolean; onPress: () => void }) {
  const Icon = folded ? ChevronDown : ChevronUp
  return (
    <button type="button" className="cc-btn" aria-expanded={!folded} onClick={onPress}>
      <Icon style={{ width: 12, height: 12 }} aria-hidden="true" />
      {folded ? SHOW_NUMBERS : HIDE_NUMBERS}
    </button>
  )
}

export function CommandCenterNumbers({ period }: { period: CommandCenterPeriod }) {
  const { folded, setFolded } = useNumbersFold()
  const frame: CardFrame = { period, periodVisible: periodShownOn(useCommandCenterSection()) }
  if (folded) return <NumbersLine period={period} button={<FoldButton folded onPress={() => setFolded(false)} />} />
  return (
    <div className="flex shrink-0 flex-col gap-[inherit]">
      <div className="flex justify-end">
        <FoldButton folded={false} onPress={() => setFolded(true)} />
      </div>
      <StatsStrip frame={frame} />
      <IsItWorkingStrip frame={frame} />
    </div>
  )
}
