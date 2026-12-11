'use client'

/**
 * PRD-300 §5.13 (US-211, US-213, US-214) — the small parts the draft screens share, in the design's look:
 * - `WorkingLine`: the one status line while Auto works, from the turn's progress and narration (no count of tiles);
 * - `AutoNote`: one note with Auto's own closing words and its one action, "Open Tools" (the lead's ruling: the draft
 *   names no app, so the note never offers to connect one), with an optional line under it;
 * - `ConnectedLine`: under the description box, the connected apps by name and that Auto never sees the figures, or
 *   the line for a workspace with nothing connected;
 * - `DraftBand`: "Draft. Nothing is saved yet.", that the person sees the figures and Auto does not, Discard and Save;
 * - `Said`: a sentence the screen says in its own words (a refusal, a saved outcome).
 */
import type { ReactNode } from 'react'
import Link from 'next/link'
import { Check, Info, Loader2, Wrench } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { BAR_BUTTON, BAR_ICON } from '@/components/dashboards/open/bar-button'
import {
  AUTO,
  AUTO_WORKING,
  DISCARD,
  DRAFT,
  DRAFT_BAND,
  NOTHING_CONNECTED_LINE,
  OPEN_TOOLS,
  YOU_SEE_FIGURES,
  connectedLine,
} from '@/lib/dashboards/labels'
import { TOOLS_PATH } from '@/lib/tools/links'
import { cn } from '@/lib/utils'

import { useConnectedApps } from './use-connected-apps'

export function WorkingLine({ doing }: { doing: string | null }) {
  return (
    <p role="status" className="inline-flex items-center gap-2 text-[12.5px] text-foreground" data-testid="working-line">
      <Loader2 aria-hidden className="h-3.5 w-3.5 flex-none animate-spin text-muted-foreground" />
      {doing ?? AUTO_WORKING}
    </p>
  )
}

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

export function AutoNote({ words, after }: { words: string; after?: string }) {
  return (
    <div className="flex flex-col gap-2" data-testid="auto-note">
      <div role="status" className="flex items-start gap-2.5 rounded-[10px] border border-border bg-card px-3 py-2.5 text-[13px]">
        <Info aria-hidden className="mt-0.5 h-4 w-4 flex-none text-muted-foreground" />
        <div className="min-w-0 flex-1">
          <span className="mb-0.5 block font-mono text-[10.5px] uppercase tracking-[0.08em] text-muted-foreground">{AUTO}</span>
          <span className="whitespace-pre-line">{words}</span>
        </div>
        <OpenToolsLink />
      </div>
      {after !== undefined && <p className="text-[13px] text-muted-foreground">{after}</p>}
    </div>
  )
}

export function ConnectedLine() {
  const apps = useConnectedApps()
  if (apps.data === undefined) return null
  return (
    <span data-testid="connected-line">{apps.data.length === 0 ? NOTHING_CONNECTED_LINE : connectedLine(apps.data)}</span>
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
