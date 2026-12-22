'use client'

/**
 * PRD-300 §5.13 (US-211, US-213) — the starting points a manager's first visit offers, where the list would be
 * (`GET /api/dashboards/starters`, `useDashboardStarters`): "Start from what is connected", the line that one press
 * makes a draft and nothing is saved until it is saved, then one card for each.
 *
 * - One with a document and one ready without a document both say "Start from this"; the page decides what a press
 *   does (open the document as a draft, or hand the sentence to Auto).
 * - One that is not ready is the closed card: its line, the app that is not connected, and "Connect <app>".
 * - With nothing connected, only the ones that need no app, then the line and "Open Tools".
 */
import Link from 'next/link'
import { Plug } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { BAR_BUTTON, BAR_ICON } from '@/components/dashboards/open/bar-button'
import { ErrorState, LoadingState } from '@/components/shared'
import { useDashboardStarters } from '@/hooks/use-dashboards'
import {
  CONNECT_AN_APP,
  LOADING_DASHBOARDS,
  STARTERS_FAILED_TITLE,
  STARTERS_LINE,
  START_FROM_CONNECTED,
  START_FROM_THIS,
  appNotConnected,
  connectApp,
  fromApps,
  starterClosed,
} from '@/lib/dashboards/labels'
import type { Starter } from '@/lib/dashboards/types'
import { themeErrorMessage } from '@/lib/theme-host/api'
import { toolsAppPath } from '@/lib/tools/links'
import { cn } from '@/lib/utils'

import { OpenToolsLink } from './draft-parts'
import { useConnectedApps } from './use-connected-apps'

const CARD = 'flex flex-col gap-2.5 rounded-xl border border-border bg-card p-4'

export interface StartersProps {
  readonly busy: boolean
  readonly onStart: (starter: Starter) => void
}

/** The starting points to offer: with nothing connected, only those that need no app. */
export function startersToOffer(starters: readonly Starter[], nothingConnected: boolean): readonly Starter[] {
  return nothingConnected ? starters.filter((starter) => starter.apps.length === 0) : starters
}

function OpenCard({ starter, busy, onStart }: StartersProps & { starter: Starter }) {
  return (
    <li className={CARD} data-testid="starter">
      <h3 className="font-serif text-[19px] font-medium leading-snug tracking-[-0.01em]">{starter.title}</h3>
      <p className="text-[13px] text-muted-foreground">
        <q>{starter.described_as}</q>
      </p>
      <div className="mt-auto flex flex-wrap items-center gap-x-3 gap-y-1.5 text-[12px] text-muted-foreground">
        <span className="font-mono text-[11px]">{fromApps(starter.apps.map((app) => app.label))}</span>
        <Button type="button" size="sm" className={cn(BAR_BUTTON, 'ml-auto')} disabled={busy} onClick={() => onStart(starter)}>
          {START_FROM_THIS}
        </Button>
      </div>
    </li>
  )
}

function ClosedCard({ starter }: { starter: Starter }) {
  const missing = starter.apps.filter((app) => !app.connected)
  const first = missing[0]
  return (
    <li className={cn(CARD, 'border-dashed bg-transparent')} data-testid="starter-closed">
      <h3 className="font-serif text-[19px] font-medium leading-snug tracking-[-0.01em]">{starter.title}</h3>
      <p className="text-[13px] text-muted-foreground">{starterClosed(starter.title, missing.map((app) => app.label))}</p>
      {first !== undefined && (
        <div className="mt-auto flex flex-wrap items-center gap-x-3 gap-y-1.5 text-[12px] text-muted-foreground">
          <span className="inline-flex items-center gap-1.5">
            <Plug aria-hidden className={BAR_ICON} />
            {appNotConnected(first.label)}
          </span>
          <Button asChild size="sm" variant="outline" className={cn(BAR_BUTTON, 'ml-auto')}>
            <Link href={toolsAppPath(first.app)}>
              <Plug aria-hidden className={BAR_ICON} />
              {connectApp(first.label)}
            </Link>
          </Button>
        </div>
      )}
    </li>
  )
}

export function Starters({ busy, onStart }: StartersProps) {
  const starters = useDashboardStarters()
  const apps = useConnectedApps()
  if (starters.isLoading) return <LoadingState variant="cards" label={LOADING_DASHBOARDS} />
  if (starters.isError) {
    return <ErrorState title={STARTERS_FAILED_TITLE} description={themeErrorMessage(starters.error)} onRetry={() => void starters.refetch()} />
  }
  const nothingConnected = apps.data !== undefined && apps.data.length === 0
  const offered = startersToOffer(starters.data ?? [], nothingConnected)
  return (
    <section className="flex flex-col gap-4" aria-label={START_FROM_CONNECTED} data-testid="starters">
      <div className="mt-2 flex flex-wrap items-baseline gap-x-3 gap-y-1">
        <h2 className="font-serif text-xl font-medium">{START_FROM_CONNECTED}</h2>
        <span className="text-[12.5px] text-muted-foreground">{STARTERS_LINE}</span>
      </div>
      <ul className="grid list-none gap-4 p-0 [grid-template-columns:repeat(auto-fill,minmax(300px,1fr))]">
        {offered.map((starter) =>
          starter.ready ? (
            <OpenCard key={starter.key} starter={starter} busy={busy} onStart={onStart} />
          ) : (
            <ClosedCard key={starter.key} starter={starter} />
          ),
        )}
      </ul>
      {nothingConnected && (
        <div className="flex flex-wrap items-center gap-3" data-testid="connect-an-app">
          <p className="text-[13px] text-foreground">{CONNECT_AN_APP}.</p>
          <OpenToolsLink />
        </div>
      )}
    </section>
  )
}
