'use client'

/**
 * PRD-293 US-409 — the pieces both Shopify syncs draw the same way: a side card with the run's state in words,
 * the last run's facts, a line for each state (loading, never run, failed, stuck, a status that did not load, a
 * start that did not happen), and the button that starts it.
 */
import type { ReactNode } from 'react'
import { RefreshCw } from 'lucide-react'

import { OUTLINE_BUTTON, StateChip } from '@/components/settings/parts/chips'
import { SideCard } from '@/components/settings/parts/section-frame'
import { RETRY } from '@/components/shared/page/page-copy'
import { Button } from '@/components/ui/button'
import { SYNC_PREVIOUS_FAILED, SYNC_STATE, SYNC_STATUS_FAILED, SYNC_STUCK } from './copy'
import type { SyncRun, SyncStatusLike } from './use-sync-run'

const EMPTY = '—'
const DURATION_DIGITS = 1

export function countWords(count: number | undefined): string {
  return count === undefined ? EMPTY : count.toLocaleString()
}

export function durationWords(seconds: number | undefined): string {
  return seconds ? `${seconds.toFixed(DURATION_DIGITS)}s` : EMPTY
}

export function SyncFacts({ facts }: { readonly facts: readonly (readonly [string, string])[] }) {
  return (
    <dl className="m-0 grid grid-cols-2 gap-y-1.5 text-xs" data-testid="sync-facts">
      {facts.map(([label, value]) => (
        <div key={label} className="contents">
          <dt className="text-muted-foreground">{label}</dt>
          <dd className="m-0 text-foreground">{value}</dd>
        </div>
      ))}
    </dl>
  )
}

function Line({ tone, children }: { readonly tone: 'quiet' | 'alert'; readonly children: ReactNode }) {
  if (tone === 'alert') return <p role="alert" className="m-0 text-[12.5px] leading-normal text-destructive">{children}</p>
  return <p className="m-0 text-[12.5px] leading-normal text-muted-foreground">{children}</p>
}

interface SyncLinesProps<T extends SyncStatusLike & { readonly error?: string }> {
  readonly run: SyncRun<T>
  readonly loadingWords: string
  readonly neverWords: string
}

/** The run's state in words, under its facts. */
export function SyncLines<T extends SyncStatusLike & { readonly error?: string }>({ run, loadingWords, neverWords }: SyncLinesProps<T>) {
  const state = run.status?.status
  return (
    <>
      {run.loading && <Line tone="quiet">{loadingWords}</Line>}
      {state === 'never_synced' && <Line tone="quiet">{neverWords}</Line>}
      {state === 'error' && <Line tone="alert">{run.status?.error || SYNC_PREVIOUS_FAILED}</Line>}
      {run.stuck && <Line tone="quiet">{SYNC_STUCK}</Line>}
      {run.statusFailed && (
        <div className="flex flex-wrap items-center gap-2">
          <Line tone="alert">{SYNC_STATUS_FAILED}</Line>
          <Button type="button" variant="outline" size="sm" onClick={run.retry}>{RETRY}</Button>
        </div>
      )}
      {run.refused && <Line tone="alert">{run.refused}</Line>}
    </>
  )
}

export interface SyncCardProps {
  readonly title: string
  readonly testId: string
  readonly run: SyncRun<SyncStatusLike>
  readonly children: ReactNode
}

/** The card, with the run's state as a chip beside the title. */
export function SyncCard({ title, testId, run, children }: SyncCardProps) {
  const state = run.status?.status ?? 'never_synced'
  const shown = state !== 'never_synced' && !(state === 'running' && run.stuck)
  return (
    <SideCard title={title} testId={testId}>
      {shown && <div className="flex"><StateChip tone={state === 'error' ? 'warning' : 'resting'} testId="sync-state">{SYNC_STATE[state]}</StateChip></div>}
      {children}
    </SideCard>
  )
}

export interface StartButtonProps {
  readonly run: SyncRun<SyncStatusLike>
  readonly label: string
  readonly busyLabel: string
  readonly onStart: () => void
}

export function StartButton({ run, label, busyLabel, onStart }: StartButtonProps) {
  return (
    <div className="flex">
      <Button type="button" variant="outline" className={OUTLINE_BUTTON} disabled={!run.canStart} onClick={onStart}>
        <RefreshCw className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
        {run.starting ? busyLabel : label}
      </Button>
    </div>
  )
}

export function SyncNote({ children }: { readonly children: ReactNode }) {
  return <p className="m-0 text-[11.5px] leading-normal text-muted-foreground">{children}</p>
}
