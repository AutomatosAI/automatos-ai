'use client'

/**
 * A Marketplace Playbook's figures, in its details: how often it was added, and how its runs went. A figure nobody has
 * measured is not drawn: the card used to say a 95% success rate and a quality of 85 for a Playbook with no runs
 * (PRD-315).
 */
import { BarChart3, CheckCircle, Users, type LucideIcon } from 'lucide-react'

const PERCENT = 100
const EXCELLENT = 0.8
const GREAT = 0.6

interface PlaybookFigure {
  readonly label: string
  readonly value: string
  readonly says: string
  readonly icon: LucideIcon
}

export interface PlaybookFiguresProps {
  readonly addedCount: number | null | undefined
  /** Out of 100; null while no run has been counted. */
  readonly successRate: number | null | undefined
  /** From 0 to 1; null while no run has been scored. */
  readonly qualityScore: number | null | undefined
}

function qualityWord(score: number): string {
  if (score >= EXCELLENT) return 'Excellent'
  return score >= GREAT ? 'Great' : 'Fair'
}

function figuresOf({ addedCount, successRate, qualityScore }: PlaybookFiguresProps): readonly PlaybookFigure[] {
  return [
    { label: 'People Using It', value: String(addedCount ?? 0), says: 'times added to a workspace', icon: Users },
    ...(successRate == null ? [] : [{ label: 'Success Rate', value: `${successRate}%`, says: 'of its runs', icon: CheckCircle }]),
    ...(qualityScore == null
      ? []
      : [{ label: 'Quality', value: (qualityScore * PERCENT).toFixed(0), says: qualityWord(qualityScore), icon: BarChart3 }]),
  ]
}

export function PlaybookFigures(props: PlaybookFiguresProps) {
  return (
    <div className="flex flex-wrap justify-around gap-4" data-testid="playbook-figures">
      {figuresOf(props).map(({ label, value, says, icon: Icon }) => (
        <div key={label} className="text-center">
          <div className="mb-1 flex items-center justify-center gap-1 text-xs text-muted-foreground">
            <Icon className="h-3 w-3" aria-hidden="true" />
            {label}
          </div>
          <div className="text-2xl font-semibold text-foreground">{value}</div>
          <div className="text-xs text-muted-foreground">{says}</div>
        </div>
      ))}
    </div>
  )
}
