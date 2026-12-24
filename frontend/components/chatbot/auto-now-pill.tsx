'use client'

/**
 * PRD-244 D5 — the small-width face of "Auto now": what needs a human, on the
 * control that opens the rail. PRD-252 R5: that is the one Needs-you number,
 * the one the Board tab and the Needs you widget show. PRD-315 5.4: it stands
 * here only while the rail is closed; the open rail says it itself. The pill is
 * on every chat page, so it reads that one number and none of the rail's lists.
 */
import { PanelRightClose, PanelRightOpen } from 'lucide-react'
import { useNeedsYou } from '@/hooks/use-needs-you'
import { needsYouBreakdown } from '@/lib/needs-you-breakdown'
import { cn } from '@/lib/utils'

interface AutoNowPillProps {
  open: boolean
  onToggle: () => void
  className?: string
  style?: React.CSSProperties
}

export function AutoNowPill({ open, onToggle, className, style }: AutoNowPillProps) {
  const { data: needsYou } = useNeedsYou()
  const needsYouTotal = needsYou?.total ?? 0
  const Icon = open ? PanelRightClose : PanelRightOpen
  const waiting = !open && needsYouTotal > 0
  const closedTitle = waiting ? `Auto now · needs you: ${needsYouBreakdown(needsYou?.counts)}` : 'Auto now · nothing needs you'
  return (
    <button
      type="button"
      onClick={onToggle}
      aria-pressed={open}
      aria-label={open ? 'Hide Auto now rail' : 'Show Auto now rail'}
      title={open ? 'Auto now' : closedTitle}
      className={cn('inline-flex items-center gap-1.5', className)}
      style={style}
    >
      <Icon style={{ width: 14, height: 14, strokeWidth: 1.6 }} />
      <span>Auto now</span>
      {waiting && <span className="auto-now-count">{needsYouTotal}</span>}
    </button>
  )
}
