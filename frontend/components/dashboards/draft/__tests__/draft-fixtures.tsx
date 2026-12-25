/**
 * PRD-300 US-213, US-214 — what the draft screens' tests share:
 * - a draft as Auto hands it over, and the draft route's answer read by Data's parser, whose figures carry a total
 *   (`FIGURE`) no request to Auto may hold;
 * - `holdTurn`: a stand-in for `describeDashboard` (the turn's seam) that keeps the request and the handlers, lets the
 *   test play what Auto does, ends when told, and ends as stopped when the screen aborts it; `settled` waits for a
 *   stopped turn's own ending;
 * - a stand-in for Tiles' surface that draws what the page gives it (the figure it was handed, the parts it draws,
 *   the parts marked changed, the selected one, the "Tell Auto" bar's marks and attached tiles) and two tiles (a figure
 *   in a row, and the table on its own), each with its real menu and the real way a tile is picked while the bar's
 *   "Attach a tile" waits.
 */
import { act } from '@testing-library/react'
import type { Mock } from 'vitest'

import { TileProvider, type TileContextValue } from '@/components/dashboards/tiles/tile-context'
import { pickProps } from '@/components/dashboards/tiles/tile-marks'
import { TileMenu } from '@/components/dashboards/tiles/tile-menu'
import { RECORD, WORKED_DOCUMENT, changeAnswer, readMessage } from '@/lib/dashboards/__tests__/fixtures'
import type { DescribeHandlers, DescribeOutcome, DescribeRequest } from '@/lib/dashboards/describe'
import { DESCRIBE_STOPPED } from '@/lib/dashboards/labels'
import { parseDashboardChange, parseDraftAnswer } from '@/lib/dashboards/parse'
import type { DashboardChange, DashboardDraft, DraftAnswer, PageMessage } from '@/lib/dashboards/types'
import { isRecord } from '@/lib/described-pages/guards'

/** A total only the draft route's answer holds. */
export const FIGURE = 4217
export const TILE_ID = 'orders_count'
export const TILE_LABEL = 'Orders since Monday'
/** The table of the worked example: on its own at the top, so it can be removed. */
export const TABLE_ID = 'latest'
export const TABLE_LABEL = 'Latest orders'
export const SENTENCE = 'Orders this week and the tasks on the board'

export type DescribeFn = (request: DescribeRequest, handlers: DescribeHandlers, signal: AbortSignal) => Promise<DescribeOutcome>

export const DRAFT: DashboardDraft = {
  title: 'Orders this week',
  described_as: SENTENCE,
  document: WORKED_DOCUMENT,
  dashboard_id: null,
}

function parsed<T>(value: T | null): T {
  if (value === null) throw new Error('the fixture is not of its shape')
  return value
}

/** `POST /api/dashboards/draft`, read: the document checked, and its message with the figures. */
export function draftAnswerOf(document: PageMessage = WORKED_DOCUMENT, total = FIGURE): DraftAnswer {
  const dataModel = readMessage(total).createSurface.dataModel
  return parsed(parseDraftAnswer({ document, messages: [{ version: '1.0', createSurface: { ...document.createSurface, dataModel } }] }))
}

/** A write's answer: the record with `audience`, and a waiting version or none. */
export function savedChange(audience: 'managers' | 'workspace', waits: boolean, id = 'd-new'): DashboardChange {
  const waiting = waits ? { version: 'v-2', by_you: true, created_at: '2026-12-11T09:00:00Z', note: null, saved_by_name: 'Ana' } : null
  return parsed(parseDashboardChange(changeAnswer({ dashboard: { ...RECORD, id, audience }, waiting })))
}

/** A refusal as the API client throws it: the status and the server's sentence. */
export function refusal(status: number, detail: string): Error {
  return Object.assign(new Error(detail), { status, body: { detail } })
}

export interface HeldTurn {
  /** Every request the screen sent, in order. */
  readonly requests: () => readonly DescribeRequest[]
  /** Plays what Auto does on the latest turn. */
  readonly play: (steps: (handlers: DescribeHandlers) => void) => Promise<void>
  /** Ends the latest turn. */
  readonly end: (outcome: DescribeOutcome) => Promise<void>
}

export function holdTurn(mock: Mock<DescribeFn>): HeldTurn {
  const requests: DescribeRequest[] = []
  let handlers: DescribeHandlers | null = null
  let finish: ((outcome: DescribeOutcome) => void) | null = null
  mock.mockImplementation(
    (request, told, signal) =>
      new Promise<DescribeOutcome>((resolve) => {
        requests.push(request)
        handlers = told
        finish = resolve
        signal.addEventListener('abort', () => resolve({ kind: 'stopped', sentence: DESCRIBE_STOPPED }))
      }),
  )
  return {
    requests: () => requests,
    play: async (steps) => {
      const current = handlers
      if (current === null) throw new Error('no turn is running')
      await act(async () => steps(current))
    },
    end: async (outcome) => {
      const current = finish
      if (current === null) throw new Error('no turn is running')
      await act(async () => current(outcome))
    },
  }
}

/**
 * Waits until every promise already settling has run its callbacks. A turn the screen stopped (Stop, Discard, or the
 * unmount at a test's end) ends a few promise steps after its abort, and its ending may put back the draft held before
 * it: a test's clean-up awaits this after unmounting and before clearing the store, so no turn writes behind the
 * clear into the next test.
 */
export async function settled(): Promise<void> {
  await act(async () => {
    await new Promise<void>((resolve) => setTimeout(resolve, 0))
  })
}

/** Every figure the draft route's answer holds, as text: none may be in what goes to Auto. */
export const FIGURE_WORDS: readonly string[] = [String(FIGURE), '1001', '1002', '42.5']

/** The total a message's data model carries for the `orders` feed, or none. */
function totalOf(messages: readonly PageMessage[]): string {
  const feeds = messages[0]?.createSurface.dataModel?.feeds
  const orders = isRecord(feeds) ? feeds.orders : undefined
  const data = isRecord(orders) ? orders.data : undefined
  const total = isRecord(data) ? data.total : undefined
  return typeof total === 'number' ? `figure ${total}` : 'no figure'
}

/** The bar's marks as text: "latest:leaving orders_count:changed". */
function marksText(tile: TileContextValue): string {
  return [...(tile.marks ?? new Map<string, string>())].map(([id, mark]) => `${id}:${mark}`).sort().join(' ')
}

function StandInTile({ id, label, tile }: { id: string; label: string; tile: TileContextValue }) {
  return (
    <section aria-label={label} tabIndex={0} {...pickProps(tile, id)}>
      <TileMenu componentId={id} label={label} />
    </section>
  )
}

/** Tiles' surface, as a page mounts it: what it was handed, and two tiles with their real menus inside the page's context. */
/** What each drawing of the stand-in was handed, newest last: the same messages mean the real surface draws no tile again. */
export const handedMessages: (readonly PageMessage[])[] = []

export function StandInSurface({ messages, tile }: { messages: readonly PageMessage[]; tile: TileContextValue }) {
  handedMessages.push(messages)
  const parts = messages[0]?.createSurface.components.map((part) => part.id) ?? []
  return (
    <TileProvider value={tile}>
      <div data-testid="surface">
        <p data-testid="surface-figure">{totalOf(messages)}</p>
        <p data-testid="surface-parts">{[...parts].sort().join(' ')}</p>
        <p data-testid="surface-changed">{[...tile.changedIds].sort().join(' ')}</p>
        <p data-testid="surface-selected">{tile.selectedId ?? 'none'}</p>
        <p data-testid="surface-marks">{marksText(tile)}</p>
        <p data-testid="surface-attached">{[...(tile.attachedIds ?? new Set<string>())].sort().join(' ')}</p>
        <StandInTile id={TILE_ID} label={TILE_LABEL} tile={tile} />
        <StandInTile id={TABLE_ID} label={TABLE_LABEL} tile={tile} />
      </div>
    </TileProvider>
  )
}
