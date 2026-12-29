'use client'

/**
 * PRD-320 US-106: a workflow as cards and arrows. A dashed arrow leads to a step that a run may skip.
 *
 * The words and the places come from the server, which draws them from the file by code. On a phone there are no arrows:
 * the cards are one list in order, and each says what it comes after.
 */
import { useMemo, useRef, type ReactNode } from 'react'

import type { Picture, PictureCard } from '@/types/workflows'
import { Arrows, placeKey } from './arrows'
import type { Look } from './looks'
import { MapCard } from './map-card'

export interface WorkflowMapProps {
  picture: Picture
  /** How a step's card is marked, when it is. */
  look?: (card: PictureCard) => Look | undefined
  /** What to draw at the foot of a step's card. */
  under?: (card: PictureCard) => ReactNode
}

/** Each row's places from left to right. A place with no card is where an arrow passes. */
function rowsOf(picture: Picture): Array<Array<PictureCard | null>> {
  const rows: Array<Array<PictureCard | null>> = []
  const put = (row: number, column: number, card: PictureCard | null) => {
    rows[row] = rows[row] ?? []
    rows[row][column] = card
  }
  picture.arrows.forEach((arrow) => arrow.through.forEach(({ row, column }) => put(row, column, null)))
  picture.cards.forEach((card) => put(card.place.row, card.place.column, card))
  return rows
}

export function WorkflowMap({ picture, look, under }: WorkflowMapProps) {
  const map = useRef<HTMLDivElement>(null)
  const rows = useMemo(() => rowsOf(picture), [picture])
  const titles = useMemo(() => Object.fromEntries(picture.cards.map((card) => [card.id, `“${card.title}”`])), [picture])
  return (
    <div className="overflow-x-auto pb-2">
      <div ref={map} className="relative mx-auto flex w-full flex-col gap-3 md:w-max md:min-w-full md:gap-10">
        <Arrows map={map} picture={picture} />
        {rows.map((row, at) => (
          <div key={at} className="relative flex flex-col gap-3 md:flex-row md:items-start md:justify-center md:gap-6">
            {row.map((card, column) =>
              card ? (
                <div
                  key={card.id}
                  data-place={placeKey(card.place)}
                  data-kind={card.kind}
                  data-scope-tier={card.scope_tier || undefined}
                >
                  <MapCard card={card} after={card.after.map((one) => titles[one])} look={look?.(card)}>
                    {under?.(card)}
                  </MapCard>
                </div>
              ) : (
                <span key={`through-${column}`} aria-hidden="true" data-place={placeKey({ row: at, column })} className="w-6 self-stretch max-md:hidden" />
              ),
            )}
          </div>
        ))}
      </div>
    </div>
  )
}
