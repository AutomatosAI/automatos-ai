'use client'

import Link from 'next/link'
import { FileText, Film, Image as ImageIcon, ArrowUpRight } from 'lucide-react'
import { deliverableHref, KIND_WORDS } from '@/lib/chat/deliverables'
import type { TurnDeliverableCard } from '@/types'

const ALIGNED_CLASS = 'max-w-[92%] space-y-2 pl-11'

export interface ThreadDeliverablesProps {
  readonly deliverables: readonly TurnDeliverableCard[]
  readonly className?: string
}

function DeliverableKindIcon({ kind }: { readonly kind: TurnDeliverableCard['kind'] }) {
  if (kind === 'image') return <ImageIcon className="h-4 w-4 shrink-0 text-primary" aria-hidden />
  if (kind === 'video') return <Film className="h-4 w-4 shrink-0 text-primary" aria-hidden />
  return <FileText className="h-4 w-4 shrink-0 text-primary" aria-hidden />
}

/**
 * PRD-304 Wave 1 — persistent inline Deliverable cards under an assistant message
 * (live from `turn_parts`, or reloaded from saved `deliverable_card@1` Message.parts).
 */
export function ThreadDeliverables({ deliverables, className = ALIGNED_CLASS }: ThreadDeliverablesProps) {
  if (deliverables.length === 0) return null
  return (
    <div className={className} data-testid="thread-deliverables">
      {deliverables.map((card) => (
        <Link
          key={card.id}
          href={deliverableHref(card.id)}
          data-testid={`deliverable-card-${card.id}`}
          className="flex items-center gap-3 rounded-lg border border-border bg-card px-3 py-2 text-sm hover:bg-accent/50 transition-colors"
        >
          <DeliverableKindIcon kind={card.kind} />
          <div className="min-w-0 flex-1">
            <div className="truncate font-medium text-foreground">{card.title}</div>
            <div className="text-xs text-muted-foreground">{KIND_WORDS[card.kind]}</div>
          </div>
          <ArrowUpRight className="h-4 w-4 shrink-0 text-muted-foreground" aria-hidden />
        </Link>
      ))}
    </div>
  )
}
