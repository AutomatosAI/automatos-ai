'use client'

/**
 * PRD-300, the "Tell Auto" bar (A6) — "Earlier": the sentences said about this unsaved version, newest first, each
 * with what Auto said and what became of it (kept, undone, stopped, no change, not sent, declined, failed). Choosing
 * one puts its sentence back in the field. The list clears on Save or Discard (the screen drops it).
 */
import { EARLIER_LINE, EARLIER_TITLE } from '@/lib/dashboards/labels-tell-auto'

import { DOCK_CARD } from './bar-look'
import { fateWords, type Exchange } from './exchanges'

export interface EarlierListProps {
  readonly exchanges: readonly Exchange[]
  readonly onChoose: (sentence: string) => void
}

export function EarlierList({ exchanges, onChoose }: EarlierListProps) {
  return (
    <section aria-label={EARLIER_TITLE} className={`${DOCK_CARD} flex max-h-[40vh] flex-col gap-2 overflow-y-auto`} data-testid="earlier-list">
      <h2 className="text-[12px] font-semibold uppercase tracking-[0.06em] text-muted-foreground">{EARLIER_TITLE}</h2>
      <ul className="flex flex-col">
        {exchanges.map((exchange) => (
          <li key={exchange.id} className="border-b border-border last:border-b-0">
            <button
              type="button"
              onClick={() => onChoose(exchange.sentence)}
              className="flex w-full items-start gap-3 rounded-md px-1 py-2 text-left hover:bg-secondary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <span className="flex min-w-0 flex-1 flex-col gap-0.5">
                <span className="truncate text-[13px] text-foreground">{exchange.sentence}</span>
                {exchange.words !== null && <span className="truncate text-[12px] text-muted-foreground">{exchange.words}</span>}
              </span>
              <span className="flex-none rounded-full border border-border px-2 py-0.5 text-[11px] text-muted-foreground">{fateWords(exchange)}</span>
            </button>
          </li>
        ))}
      </ul>
      <p className="text-[12px] text-muted-foreground">{EARLIER_LINE}</p>
    </section>
  )
}
