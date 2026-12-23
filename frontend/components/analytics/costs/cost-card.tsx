'use client'

import type { ReactNode } from 'react'

import { SettingsCard } from '@/components/shared/fold/settings-card'
import type { CardOpening } from '@/components/shared/fold/use-card-state'
import { FiguresFailed } from '../read-failed'
import { NOT_READ } from './spend-lines'

/** The blocks that fold, in the order they are drawn. */
export const COST_CARDS = ['work', 'providers', 'lanes', 'models', 'agents', 'projections', 'comparison', 'openrouter'] as const
export type CostCardId = (typeof COST_CARDS)[number]

interface CostCardProps {
  readonly id: CostCardId
  readonly title: string
  readonly description: string
  /** The closed block's total, in one line. */
  readonly summary: string
  readonly opening: CardOpening
  /** The block's own figures could not be read. */
  readonly failed?: boolean
  /** What could not be read: "The spend by provider". */
  readonly what: string
  readonly onRetry: () => void
  readonly children: ReactNode
}

/** One block of LLM & Costs: closed, its total in a line; open, its rows. A read that failed says so in both. */
export function CostCard({ id, title, description, summary, opening, failed = false, what, onRetry, children }: CostCardProps) {
  // The card opened itself because the read failed: it stays open once the figures are there.
  const retry = () => {
    opening.onOpenChange(true)
    onRetry()
  }
  return (
    <SettingsCard testId={`costs-${id}`} title={title} description={description} summary={failed ? NOT_READ : summary} {...opening}>
      <div className="min-w-0 py-2">{failed ? <FiguresFailed what={what} onRetry={retry} /> : children}</div>
    </SettingsCard>
  )
}

/** In an open block with no rows. */
export function NothingHere({ children }: { readonly children: ReactNode }) {
  return <p className="m-0 py-6 text-center text-sm text-muted-foreground">{children}</p>
}
