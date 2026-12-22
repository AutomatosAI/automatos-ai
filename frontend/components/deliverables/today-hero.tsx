/**
 * TodayHero — top-of-page "what did the team make today?" panel.
 *
 * Replaces the older `created-today.tsx`. Wider card with a headline,
 * type-count pills, and a horizontal strip of thumbnails. Heartbeats
 * are excluded — they go to the System Strip.
 *
 * PRD-315 4.2: the panel is drawn only when something shipped today. With
 * nothing to show it is one line, so the page starts with its rows. A day that
 * could not be read says that, and never "nothing shipped".
 */

'use client'

import { useCallback, useMemo, useRef, useState, type ReactNode } from 'react'
import { format } from 'date-fns'
import { ChevronLeft, ChevronRight, Loader2 } from 'lucide-react'

import { cn } from '@/lib/utils'
import {
  FEED_DEFAULT_FILTERS,
  useDeliverables,
  type Deliverable,
  type FilterState,
} from '@/hooks/use-deliverables-api'
import { TOUCH_TARGET } from '@/components/shared/fold/chips'
import { DeliverablePreview } from '@/components/workspace/gallery-view/deliverable-preview'
import { DeliverableCard } from '@/components/workspace/gallery-view/deliverable-card'
import {
  DELIVERABLE_ACCENTS,
  isDeliverableType,
  type DeliverableType,
} from '@/components/icons/deliverable-icon'

const TODAY_FILTERS: FilterState = {
  ...FEED_DEFAULT_FILTERS,
  date_range: 'today',
}

const TYPE_PILL_ORDER: DeliverableType[] = [
  'image', 'video', 'slide', 'report', 'document', 'spreadsheet', 'code', 'blog_post',
]

const TYPE_PILL_LABEL_SINGULAR: Record<DeliverableType, string> = {
  report: 'report',
  image: 'image',
  document: 'doc',
  code: 'code file',
  slide: 'slide',
  spreadsheet: 'spreadsheet',
  blog_post: 'blog post',
  video: 'video',
}

const TYPE_PILL_LABEL_PLURAL: Record<DeliverableType, string> = {
  report: 'reports',
  image: 'images',
  document: 'docs',
  code: 'code files',
  slide: 'slides',
  spreadsheet: 'spreadsheets',
  blog_post: 'blog posts',
  video: 'videos',
}

function pluralize(type: DeliverableType, count: number): string {
  return count === 1 ? TYPE_PILL_LABEL_SINGULAR[type] : TYPE_PILL_LABEL_PLURAL[type]
}

interface TypePillProps {
  type: DeliverableType
  count: number
}

function TypePill({ type, count }: TypePillProps) {
  const accent = DELIVERABLE_ACCENTS[type]
  return (
    <div className="inline-flex items-center gap-1.5 rounded-full border border-border bg-card/40 px-3 py-1 text-xs">
      <span
        className="inline-block h-1.5 w-1.5 rounded-full"
        style={{ backgroundColor: accent.hex }}
      />
      <span className="font-semibold tabular-nums text-foreground">{count}</span>
      <span className="text-muted-foreground">{pluralize(type, count)}</span>
    </div>
  )
}

export interface TodayHeroProps {
  className?: string
}

/** One line in the panel's place. */
function TodayLine({ className, children }: { className?: string; children: ReactNode }) {
  return (
    <p data-testid="today-line" className={cn('text-sm text-muted-foreground', className)}>
      {children}
    </p>
  )
}

export function TodayHero({ className }: TodayHeroProps) {
  const { data, isLoading, isError, refetch } = useDeliverables(TODAY_FILTERS)

  const deliverables = useMemo<Deliverable[]>(() => {
    if (!data?.pages) return []
    return data.pages.flatMap((page) => page.deliverables)
  }, [data])

  if (deliverables.length > 0) {
    const total = data?.pages?.[0]?.total ?? deliverables.length
    return <TodayPanel className={className} deliverables={deliverables} total={total} />
  }
  if (isLoading) {
    return (
      <TodayLine className={className}>
        <Loader2 className="mr-2 inline h-4 w-4 animate-spin" aria-hidden="true" />
        Loading today&apos;s deliverables…
      </TodayLine>
    )
  }
  if (isError) {
    return (
      <TodayLine className={className}>
        What shipped today could not be read.{' '}
        <button
          type="button"
          onClick={() => void refetch()}
          className={cn('font-medium text-primary hover:underline', TOUCH_TARGET)}
        >
          Try again
        </button>
      </TodayLine>
    )
  }
  return (
    <TodayLine className={className}>
      <span className="font-medium text-foreground">Nothing shipped today yet.</span>
      <span className="max-sm:hidden"> New work shows here as your agents finish it.</span>
    </TodayLine>
  )
}

interface TodayPanelProps {
  className?: string
  deliverables: Deliverable[]
  total: number
}

function TodayPanel({ className, deliverables, total }: TodayPanelProps) {
  const [previewId, setPreviewId] = useState<string | null>(null)
  const [previewOpen, setPreviewOpen] = useState(false)
  const scrollRef = useRef<HTMLDivElement>(null)

  const typeCounts = useMemo<Record<string, number>>(() => {
    const counts: Record<string, number> = {}
    for (const d of deliverables) {
      counts[d.artifact_type] = (counts[d.artifact_type] ?? 0) + 1
    }
    return counts
  }, [deliverables])

  const handleCardClick = useCallback((d: Deliverable) => {
    setPreviewId(d.id)
    setPreviewOpen(true)
  }, [])

  const handlePreviewOpenChange = useCallback((open: boolean) => {
    setPreviewOpen(open)
    if (!open) setTimeout(() => setPreviewId(null), 200)
  }, [])

  const scroll = useCallback((direction: 'left' | 'right') => {
    const el = scrollRef.current
    if (!el) return
    const amount = direction === 'left' ? -320 : 320
    el.scrollBy({ left: amount, behavior: 'smooth' })
  }, [])

  const todayLabel = format(new Date(), 'EEEE, MMM d')

  return (
    <div
      className={cn(
        'relative overflow-hidden rounded-xl border border-border bg-gradient-to-br from-card/60 via-card/30 to-card/10 px-6 py-6',
        className,
      )}
    >
      {/* Soft brand glow top-right */}
      <div
        aria-hidden
        className="pointer-events-none absolute -right-24 -top-24 h-72 w-72 rounded-full bg-primary/10 blur-3xl"
      />

      {/* Headline + stats */}
      <div className="relative mb-5 flex flex-wrap items-start justify-between gap-4">
        <div>
          <h2 className="text-xl font-semibold tracking-tight text-foreground">
            Your team made{' '}
            <span className="text-primary">
              {total} {total === 1 ? 'thing' : 'things'}
            </span>{' '}
            today
          </h2>
          <p className="mt-1 text-sm text-muted-foreground">{todayLabel}</p>
        </div>
        <div className="flex flex-wrap gap-1.5">
          {TYPE_PILL_ORDER.filter((t) => (typeCounts[t] ?? 0) > 0).map((type) => (
            <TypePill key={type} type={type} count={typeCounts[type] ?? 0} />
          ))}
          {Object.entries(typeCounts)
            .filter(([key]) => !isDeliverableType(key))
            .map(([key, count]) => (
              <div
                key={key}
                className="inline-flex items-center gap-1.5 rounded-full border border-border bg-card/40 px-3 py-1 text-xs"
              >
                <span className="font-semibold tabular-nums text-foreground">{count}</span>
                <span className="text-muted-foreground">{key}</span>
              </div>
            ))}
        </div>
      </div>

      {/* Strip of thumbnails */}
      <div className="relative">
        {deliverables.length > 4 && (
          <div className="pointer-events-none absolute right-0 top-0 z-10 hidden translate-y-[-2.25rem] gap-1 sm:flex">
            <button
              type="button"
              onClick={() => scroll('left')}
              className="pointer-events-auto rounded-md border border-border bg-card/80 p-1 text-muted-foreground backdrop-blur transition hover:border-primary/40 hover:text-foreground"
              aria-label="Scroll left"
            >
              <ChevronLeft className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={() => scroll('right')}
              className="pointer-events-auto rounded-md border border-border bg-card/80 p-1 text-muted-foreground backdrop-blur transition hover:border-primary/40 hover:text-foreground"
              aria-label="Scroll right"
            >
              <ChevronRight className="h-4 w-4" />
            </button>
          </div>
        )}
        <div
          ref={scrollRef}
          className="flex snap-x snap-mandatory gap-3 overflow-x-auto pb-2 scrollbar-thin scrollbar-track-transparent scrollbar-thumb-border"
        >
          {deliverables.map((d) => (
            <div key={d.id} data-testid="deliverable" className="w-44 shrink-0 snap-start sm:w-52">
              <DeliverableCard deliverable={d} onClick={handleCardClick} />
            </div>
          ))}
        </div>
      </div>

      <DeliverablePreview
        deliverableId={previewId}
        open={previewOpen}
        onOpenChange={handlePreviewOpenChange}
      />
    </div>
  )
}
