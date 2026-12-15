'use client'

/**
 * PRD-300 §5.13 (US-211, US-213, US-214) — the small parts the draft screens share, in the design's look (what Auto
 * is doing and what it said are the "Tell Auto" bar's answer card now, ./answer-card.tsx):
 * - `OpenToolsLink`: the one action a note from Auto offers, "Open Tools" (the lead's ruling: the draft names no app,
 *   so it never offers to connect one);
 * - `ConnectedLine`: under the description box, the connected apps by name and that Auto never sees the figures, or
 *   the line for a workspace with nothing connected;
 * - `DraftBand`: "Draft. Nothing is saved yet.", that the person sees the figures and Auto does not, Discard and Save;
 * - `Said`: a sentence the screen says in its own words (a refusal, a saved outcome).
 */
import type { ReactNode } from 'react'
import Link from 'next/link'
import { Check, Wrench } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { BAR_BUTTON, BAR_ICON } from '@/components/dashboards/open/bar-button'
import {
  CONNECT_TELEMETRY_CTA,
  DISCARD,
  DRAFT,
  DRAFTED_WITH_AUTO,
  DRAFT_BAND,
  NOTHING_CONNECTED_LINE,
  OPEN_TOOLS,
  YOU_SEE_FIGURES,
  connectedLine,
} from '@/lib/dashboards/labels'
import { TOOLS_PATH } from '@/lib/tools/links'
import { cn } from '@/lib/utils'

import { useConnectedSourceSummary } from './use-connected-apps'

export function OpenToolsLink() {
  return (
    <Button asChild size="sm" variant="outline" className={BAR_BUTTON}>
      <Link href={TOOLS_PATH}>
        <Wrench aria-hidden className={BAR_ICON} />
        {OPEN_TOOLS}
      </Link>
    </Button>
  )
}

export function ConnectedLine() {
  const summary = useConnectedSourceSummary()
  if (summary.data === undefined) return null
  const { names, hasDatasources } = summary.data
  return (
    <span data-testid="connected-line" className="inline-flex flex-wrap items-center gap-x-2 gap-y-1">
      <span>{names.length === 0 ? NOTHING_CONNECTED_LINE : connectedLine(names)}</span>
      {!hasDatasources && (
        <Link
          href={`${TOOLS_PATH}#telemetry-datasources`}
          className="text-primary underline-offset-2 hover:underline"
          data-testid="connect-telemetry-cta"
        >
          {CONNECT_TELEMETRY_CTA} →
        </Link>
      )}
    </span>
  )
}

export function DraftBand({ save, saving, onDiscard, onSave }: {
  /** The save's words; null for a draft that cannot be saved (its figures were refused). */
  save: string | null
  saving: boolean
  onDiscard: () => void
  onSave: () => void
}) {
  return (
    <div
      role="region"
      aria-label={DRAFT}
      className="flex flex-wrap items-center gap-x-4 gap-y-2.5 rounded-xl bg-primary px-4 py-3 text-primary-foreground"
      data-testid="draft-band"
    >
      <b className="font-semibold">{DRAFT_BAND}</b>
      <span
        data-testid="eu-ai-act-provenance-badge"
        className="rounded-full bg-primary-foreground/15 px-2 py-0.5 text-[11px] font-medium"
      >
        {DRAFTED_WITH_AUTO}
      </span>
      <span className="text-[13px]">{YOU_SEE_FIGURES}</span>
      <span className="ml-auto flex flex-wrap gap-2">
        <Button type="button" size="sm" variant="ghost" className={cn(BAR_BUTTON, 'text-primary-foreground hover:bg-primary-foreground/10 hover:text-primary-foreground')} onClick={onDiscard}>
          {DISCARD}
        </Button>
        {save !== null && (
          <Button type="button" size="sm" className={cn(BAR_BUTTON, 'bg-primary-foreground text-primary hover:bg-primary-foreground/90')} onClick={onSave} disabled={saving}>
            {save}
          </Button>
        )}
      </span>
    </div>
  )
}

export function Said({ children, alert = false }: { children: ReactNode; alert?: boolean }) {
  if (alert) {
    return (
      <p role="alert" className="rounded-lg border border-border bg-card px-4 py-3 text-[13px] text-foreground">
        {children}
      </p>
    )
  }
  return (
    <p role="status" className="inline-flex items-center gap-2 self-start rounded-lg bg-secondary px-2.5 py-1.5 text-[12.5px] text-foreground" data-testid="saved-outcome">
      <Check aria-hidden className="h-3.5 w-3.5 text-success" />
      {children}
    </p>
  )
}
