'use client'

/**
 * PRD-293 US-401 (§4.5, the design's Form-loading, Form-failed and Channels-failed frames) — a section's two
 * states before it can be edited.
 * - Loading says so in words ("Loading Auto's settings…") and holds the shape of the cards to come, in the
 *   section's own columns, so the page does not jump when the read answers.
 * - A failed load is a bordered card in the destructive tone: it says what did not load, says nothing was
 *   changed, and offers Retry. It is drawn in place of the section's cards, never as an empty list, and the
 *   caller draws no Save beside it: a failed load must never be saved over real settings.
 */
import type { ReactNode } from 'react'
import { AlertTriangle, RotateCw } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { NOTHING_CHANGED, RETRY, didNotLoad, loadingWords } from './page-copy'
import { TabColumns } from './columns'
import type { TabColumnsProps } from './columns'

const CARD_CLASS = 'flex flex-col rounded-lg border border-border bg-card'
const SKELETON_TONE_CLASS = 'rounded-md bg-muted/70'
const DEFAULT_ROWS = 3
const DEFAULT_MAIN_CARDS = 2

/** A card's shape while it loads: a title, a line, and rows of a label beside a control. Hidden from readers. */
export function SkeletonCard({ rows = DEFAULT_ROWS }: { readonly rows?: number }) {
  return (
    <div className={`${CARD_CLASS} gap-2.5 px-6 pb-1.5 pt-5`} aria-hidden="true" data-testid="skeleton-card">
      <Skeleton className={`h-3.5 w-[28%] ${SKELETON_TONE_CLASS}`} />
      <Skeleton className={`h-2.5 w-[52%] ${SKELETON_TONE_CLASS}`} />
      <div className="flex flex-col pt-1.5">
        {Array.from({ length: rows }, (_, row) => (
          <div key={row} className="flex items-center justify-between gap-6 border-t border-border/60 py-[18px]" data-testid="skeleton-row">
            <div className="flex flex-1 flex-col gap-2">
              <Skeleton className={`h-3 w-[34%] ${SKELETON_TONE_CLASS}`} />
              <Skeleton className={`h-2.5 w-[72%] ${SKELETON_TONE_CLASS}`} />
            </div>
            <Skeleton className={`h-8 w-[120px] ${SKELETON_TONE_CLASS}`} />
          </div>
        ))}
      </div>
    </div>
  )
}

type ColumnSizes = Pick<TabColumnsProps, 'sideBasis' | 'gap' | 'cardGap' | 'sideWidth'>

export interface PageLoadingProps {
  /** What is loading, as the words say it: "Auto's settings" reads "Loading Auto's settings…". */
  readonly name: string
  /** How many cards the main column holds while loading; 2 by default. */
  readonly mainCards?: number
  /** How many cards the side column holds while loading; 0 (no side) by default. */
  readonly sideCards?: number
  /** The columns' sizes, as the loaded section will draw them. */
  readonly columns?: ColumnSizes
  /** `page-loading` by default. */
  readonly testId?: string
}

function cardsOf(count: number): ReactNode {
  return Array.from({ length: count }, (_, card) => <SkeletonCard key={card} />)
}

export function PageLoading({ name, mainCards = DEFAULT_MAIN_CARDS, sideCards = 0, columns, testId = 'page-loading' }: PageLoadingProps) {
  return (
    <div aria-busy="true" className="flex flex-col gap-3.5" data-testid={testId}>
      <p role="status" className="text-[13.5px] font-medium text-foreground">{loadingWords(name)}</p>
      <TabColumns {...columns} main={cardsOf(mainCards)} side={sideCards > 0 ? cardsOf(sideCards) : null} testId={`${testId}-columns`} />
    </div>
  )
}

export interface LoadFailedCardProps {
  /** What did not load, as the heading says it: "Auto's settings" reads "Auto's settings did not load". */
  readonly name: string
  /** One more sentence after "Nothing was changed." (what keeps working meanwhile); none by default. */
  readonly detail?: string
  readonly onRetry: () => void
  /** `load-failed-card` by default. */
  readonly testId?: string
}

export function LoadFailedCard({ name, detail, onRetry, testId = 'load-failed-card' }: LoadFailedCardProps) {
  const body = detail ? `${NOTHING_CHANGED} ${detail}` : NOTHING_CHANGED
  return (
    <section role="alert" className="flex flex-col items-start gap-2.5 rounded-lg border border-destructive/50 bg-card p-6" data-testid={testId}>
      <div className="flex items-center gap-2.5">
        <AlertTriangle className="h-[18px] w-[18px] shrink-0 text-destructive" aria-hidden="true" />
        <h2 className="text-[15px] font-semibold leading-snug text-foreground">{didNotLoad(name)}</h2>
      </div>
      <p className="text-[13px] leading-normal text-muted-foreground">{body}</p>
      <Button type="button" variant="outline" size="sm" onClick={onRetry}>
        <RotateCw className="mr-1.5 h-[15px] w-[15px]" aria-hidden="true" />
        {RETRY}
      </Button>
    </section>
  )
}
