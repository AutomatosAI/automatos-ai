/**
 * PRD-300 (owner's decision of 13 Dec 2026) — what the chat-card tests share: a stand-in for the dashboards' surface
 * that draws the figure it was handed, a fake IntersectionObserver the test brings into view, and a query client.
 */
import type { ReactNode } from 'react'
import { act } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'

import type { PageMessage } from '@/lib/dashboards/types'
import { isRecord } from '@/lib/described-pages/guards'

const SILENT = { log: () => undefined, warn: () => undefined, error: () => undefined }

/** The figure a message's data model carries for its one feed, as text. */
function figureOf(messages: readonly PageMessage[]): string {
  const feeds = messages[0]?.createSurface.dataModel?.feeds
  const state = isRecord(feeds) ? Object.values(feeds)[0] : undefined
  const data = isRecord(state) ? state.data : undefined
  return isRecord(data) ? String(data.value) : 'no figure'
}

/** The dashboards' surface, as the card mounts it: what it was handed. */
export function StandInSurface({ messages }: { messages: readonly PageMessage[] }) {
  return <p data-testid="card-figure">{figureOf(messages)}</p>
}

type Callback = (entries: Array<{ isIntersecting: boolean }>) => void

/** Every IntersectionObserver made, while one is watching something. */
const watching = new Set<Callback>()

export class FakeObserver {
  private readonly callback: Callback
  constructor(callback: Callback) {
    this.callback = callback
  }
  observe() {
    watching.add(this.callback)
  }
  disconnect() {
    watching.delete(this.callback)
  }
  unobserve() {
    watching.delete(this.callback)
  }
  takeRecords() {
    return []
  }
}

/** Brings every watched card into view. */
export function scrollIntoView() {
  act(() => {
    for (const callback of [...watching]) callback([{ isIntersecting: true }])
  })
}

export function forgetObservers() {
  watching.clear()
}

export function newClient(): QueryClient {
  return new QueryClient({ logger: SILENT, defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
}

export function wrapperOf(client: QueryClient) {
  return function Wrapper({ children }: { children: ReactNode }) {
    return <QueryClientProvider client={client}>{children}</QueryClientProvider>
  }
}
