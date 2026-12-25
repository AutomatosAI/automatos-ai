'use client'

/**
 * PRD-244 review batch 2 (Gerard, 2026-09-17) — "Needs you": the one widget
 * for everything only a human can move.
 *
 * PRD-252 R1: a row opens the thing itself, not the tab that lists it: the
 * ticket in review, the question inside its ticket, an approval at its ticket,
 * a mission at its plan. "All →" still lands on the tab that owns the family.
 *
 * PRD-252 R5: the number and the rows come from one endpoint (useNeedsYou), the
 * number the Board tab, ATTENTION and Auto's pill show. Every row is listed, so
 * the header's number is the rows below it; a family with more than the
 * endpoint lists says how many more.
 *
 * F246: a stuck ticket (one nothing will move until the owner does) is its own
 * family, each row saying why.
 *
 * F274: every row is named by its ticket's number, an approval by the ticket it
 * lets go ahead. The steps a mission left open when it ended are one decision,
 * the mission's, so they are one row that names each step and opens the mission.
 *
 * PRD-268 US-W04: each row also says where it stands, in the words every surface
 * uses (◆ Needs you, ✕ Couldn't finish), what happens next and, on a failed row,
 * Try again, from the row's own fields (RowStatusLabel). The families run in the
 * order the owner acts on them, so the rows that need the owner come before the
 * failed ones.
 */
import Link from 'next/link'
import { AlertTriangle, CheckCircle2, CircleSlash, ClipboardCheck, HelpCircle, Loader2, ShieldCheck, XCircle } from 'lucide-react'
import type { LucideIcon } from 'lucide-react'
import { useNeedsYou, type NeedsYou, type NeedsYouAskRow, type NeedsYouTicketRow, type StuckWhy } from '@/hooks/use-needs-you'
import { AUTO_NOW_LINKS, questionPreview } from '@/components/chatbot/auto-now-rail'
import { cn } from '@/lib/utils'
import { QUESTIONS_HREF, missionHref, ticketHref } from '@/lib/ticket-links'
import { workflowRunHref } from '@/lib/workflow-links'
import { numberedTitle } from '@/components/activity/board/ticket-kind'
import { RowStatusLabel } from '@/components/proactive/row-status'
import { NO_RETRY, useCanAct } from '@/components/command-center/use-can-act'
import type { RetryTarget } from '@/components/proactive/use-row-retry'
import type { RowStatus } from '@/lib/proactive/types'
import { NotLoadedDash } from './widget-read-state'

export function formatAge(iso: string | null | undefined): string {
  if (!iso) return ''
  const seconds = Math.floor((Date.now() - new Date(iso).getTime()) / 1000)
  if (seconds < 60) return `${seconds}s`
  const mins = Math.floor(seconds / 60)
  if (mins < 60) return `${mins}m`
  const hours = Math.floor(mins / 60)
  if (hours < 24) return `${hours}h`
  return `${Math.floor(hours / 24)}d`
}

/**
 * A ticket opens in the board's viewer; a row whose decision is its mission's opens the mission.
 * F293: a mission step's row names its mission but opens the step, where you check it.
 */
export function ticketRowHref(row: NeedsYouTicketRow): string {
  if (row.run_id) return workflowRunHref(row.run_id)
  return row.opens === 'mission' && row.mission_id ? missionHref(row.mission_id) : ticketHref(row.ticket_id)
}

/** A workflow's ask opens its run; a question or approval opens inside its ticket; a mission at its plan; anything else on its tab. */
export function askRowHref(row: NeedsYouAskRow, fallback: string): string {
  if (row.run_id) return workflowRunHref(row.run_id)
  if (row.source === 'mission') return missionHref(row.id)
  return row.ticket_id != null ? ticketHref(row.ticket_id, row.id) : fallback
}

// F207: a list that could not be loaded is never "Nothing on your plate".
export const NEEDS_YOU_NOT_LOADED = 'What needs you could not be loaded. Try again shortly.'

interface ShownRow {
  key: string
  href: string
  title: string
  meta: string
  /** PRD-268 US-W04: the row's status fields, as the endpoint sent them. */
  status: RowStatus
  /** What the row's Try again acts on. */
  target: RetryTarget
}

const by = (who: string | null, at: string | null) => [who ?? 'An agent', at && `${formatAge(at)} ago`].filter(Boolean).join(' · ')
// A failed ticket runs again; a failed mission card (its decision is the mission's) is replanned.
const ticketTarget = (r: NeedsYouTicketRow): RetryTarget => ({ ticketId: r.ticket_id, missionId: r.mission_id })
const askTarget = (r: NeedsYouAskRow): RetryTarget => ({ ticketId: r.ticket_id, missionId: r.source === 'mission' ? r.id : r.mission_id ?? null })

// PRD-252 R4: a ticket is named by its number and title, so two alike can be told apart.
function ticketRows(rows: NeedsYouTicketRow[]): ShownRow[] {
  return rows.map((r) => ({
    key: `t${r.ticket_id}`, href: ticketRowHref(r),
    title: numberedTitle(r.number, r.title ?? `Ticket ${r.ticket_id}`), meta: by(r.agent_name, r.at),
    status: r, target: ticketTarget(r),
  }))
}

/** F246: why nothing will move a stuck ticket, in the owner's words. */
export const STUCK_WHY: Record<StuckWhy, string> = {
  no_host: 'Waiting for a CLI host that is not online',
  no_agent: 'Assigned to no agent',
  not_picked_up: 'Waiting, but nothing will run it',
  mission_ended: 'Its mission has ended',
  step_failed: 'It failed its mission\'s check, and the mission waits',
  over_budget: 'Paused at its budget: raise it or resume',
  out_of_credit: 'Paused: the AI credit ran out. Top up, then resume',
  limit_asks: 'Paused: the spending limit stopped a step part-way. Resume or cancel',
  workflow_stuck: 'Nobody here can end this wait as things are',
}

function stuckRow(r: NeedsYouTicketRow): ShownRow {
  const [shown] = ticketRows([r])
  // PRD-320: two steps of one run can be stuck, and no agent has the ticket.
  if (r.run_id) return { ...shown, key: `w${r.run_id}${r.title}`, meta: [STUCK_WHY.workflow_stuck, r.at && `${formatAge(r.at)} ago`].filter(Boolean).join(' · ') }
  return r.why ? { ...shown, meta: `${STUCK_WHY[r.why]} · ${shown.meta}` } : shown
}

/** F274: the stuck steps that `r`'s mission left open when it ended (`r` alone for any other row). */
function endedMissionSteps(rows: NeedsYouTicketRow[], r: NeedsYouTicketRow): NeedsYouTicketRow[] {
  if (r.why !== 'mission_ended' || !r.mission_id) return [r]
  return rows.filter((s) => s.why === 'mission_ended' && s.mission_id === r.mission_id)
}

/** F274: one ended mission's open steps as one row: the mission, naming each step, opening the mission. */
function missionStepsRow(steps: NeedsYouTicketRow[]): ShownRow {
  const [first] = steps
  const numbers = [...steps].sort((a, b) => a.ticket_id - b.ticket_id).map((s) => s.number).filter(Boolean)
  return {
    key: `m${first.mission_id}`, href: ticketRowHref(first),
    title: numberedTitle(first.mission_number, first.mission_title ?? 'A mission'),
    meta: `${steps.length} steps left open when it ended${numbers.length ? `: ${numbers.join(', ')}` : ''}`,
    status: first, target: ticketTarget(first),
  }
}

// F274: a mission's steps are listed once, where its newest one would be.
function stuckRows(rows: NeedsYouTicketRow[]): ShownRow[] {
  return rows.flatMap((r): ShownRow[] => {
    const steps = endedMissionSteps(rows, r)
    if (steps.length === 1) return [stuckRow(r)]
    return steps[0] === r ? [missionStepsRow(steps)] : []
  })
}

// A question is titled in its own words; its ticket's number goes beside who asked.
function questionRows(rows: NeedsYouAskRow[]): ShownRow[] {
  return rows.map((r) => ({
    key: `${r.source}${r.id}`, href: askRowHref(r, QUESTIONS_HREF),
    title: questionPreview(r.title ?? ''), meta: [r.number, by(r.agent_name, r.at)].filter(Boolean).join(' · '),
    status: r, target: askTarget(r),
  }))
}

// F246, F274: an approval is named as a ticket row is, by number and title: a mission's
// plan, or the ticket the owner lets go ahead.
function approvalRows(rows: NeedsYouAskRow[]): ShownRow[] {
  return rows.map((r) => ({
    key: `${r.source}${r.id}`, href: askRowHref(r, AUTO_NOW_LINKS.governance),
    title: numberedTitle(r.number, r.title ?? (r.source === 'mission' ? 'A mission plan' : 'An approval')),
    meta: r.source === 'grant' ? by(r.agent_name, r.at) : `${r.source === 'mission' ? 'Mission plan' : 'Workflow'}${r.at ? ` · waiting ${formatAge(r.at)}` : ''}`,
    status: r, target: askTarget(r),
  }))
}

interface Family {
  title: string
  href: string
  icon: LucideIcon
  count: number
  /** How many of `count` the endpoint listed: one shown row can stand for several (F274). */
  listed: number
  rows: ShownRow[]
}

/** The five families, in the order the owner acts on them. */
export function families(data: NeedsYou): Family[] {
  const { counts, rows } = data
  const board = AUTO_NOW_LINKS.board
  return [
    { title: 'In review', href: board, icon: ClipboardCheck, count: counts.review, listed: rows.review.length, rows: ticketRows(rows.review) },
    { title: 'Questions', href: AUTO_NOW_LINKS.questions, icon: HelpCircle, count: counts.question, listed: rows.question.length, rows: questionRows(rows.question) },
    { title: 'Approvals', href: AUTO_NOW_LINKS.governance, icon: ShieldCheck, count: counts.approval, listed: rows.approval.length, rows: approvalRows(rows.approval) },
    { title: 'Stuck', href: board, icon: CircleSlash, count: counts.stuck, listed: rows.stuck.length, rows: stuckRows(rows.stuck) },
    { title: 'Failed', href: board, icon: XCircle, count: counts.failed, listed: rows.failed.length, rows: ticketRows(rows.failed) },
  ]
}

const rowClass = 'block w-full rounded-lg border border-border/50 bg-muted/30 p-2 text-left transition-colors hover:bg-muted/60'
const linkClass = 'text-[10px] text-muted-foreground underline-offset-2 hover:text-foreground hover:underline'

/** A row opens the thing itself; its status, next step and Try again sit under it, outside the link. */
function NeedsYouRow({ row, icon: Icon }: { row: ShownRow; icon: LucideIcon }) {
  // PRD-292 §4.10: a viewer sees where the row stands, never Try again.
  const target = useCanAct() ? row.target : NO_RETRY
  return (
    <div className={rowClass}>
      <Link href={row.href as any} className="block">
        <div className="flex items-start gap-2">
          <Icon className="w-3 h-3 mt-0.5 shrink-0 text-muted-foreground" />
          <span className="text-xs leading-snug line-clamp-2 flex-1">{row.title}</span>
        </div>
        {row.meta && <div className="pl-5 text-[10px] text-muted-foreground">{row.meta}</div>}
      </Link>
      <RowStatusLabel row={row.status} target={target} title={row.title} className="mt-1 pl-5" />
    </div>
  )
}

function Section({ family }: { family: Family }) {
  const { title, href, icon: Icon, count, listed, rows } = family
  if (count === 0) return null
  const more = count - listed
  return (
    <div className="space-y-1.5" aria-label={title}>
      <div className="flex items-center justify-between">
        <p className="text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
          {title} · {count}
        </p>
        <Link href={href as any} className={linkClass}>All →</Link>
      </div>
      {rows.map((row) => <NeedsYouRow key={row.key} row={row} icon={Icon} />)}
      {more > 0 && <Link href={href as any} className={cn(linkClass, 'block')}>{more} more →</Link>}
    </div>
  )
}

function Body({ query }: { query: ReturnType<typeof useNeedsYou> }) {
  if (query.isLoading) {
    return (
      <div className="flex items-center justify-center h-full">
        <Loader2 className="w-5 h-5 animate-spin text-muted-foreground" />
      </div>
    )
  }
  if (query.isError || !query.data) {
    return <p role="status" className="text-xs text-warning">{NEEDS_YOU_NOT_LOADED}</p>
  }
  if (query.data.total === 0) {
    return (
      <div className="flex flex-col items-center justify-center py-6 text-muted-foreground">
        <CheckCircle2 className="w-8 h-8 mb-2 opacity-30" />
        <p className="text-xs">Nothing on your plate. Grab a tea.</p>
      </div>
    )
  }
  return <>{families(query.data).map((family) => <Section key={family.title} family={family} />)}</>
}

interface NeedsYouWidgetProps {
  className?: string
}

/** The header's icon tone: muted when the list failed (PRD-292 US-205), never the healthy green. */
function headerTone(failed: boolean, total: number): string {
  if (failed) return 'text-muted-foreground'
  return total > 0 ? 'text-warning' : 'text-success'
}

export function NeedsYouWidget({ className }: NeedsYouWidgetProps) {
  const query = useNeedsYou()
  const total = query.data?.total ?? 0
  // F207: the body says the list could not be loaded on any error; the header agrees with it.
  const failed = query.isError === true

  return (
    <div className={cn('h-full flex flex-col', className)}>
      <div className="flex items-center justify-between px-4 py-3 border-b border-border/50">
        <div className="flex items-center gap-2">
          <AlertTriangle className={cn('w-4 h-4', headerTone(failed, total))} />
          <h3 className="text-sm font-semibold">Needs you</h3>
        </div>
        {failed ? (
          <NotLoadedDash />
        ) : (
          total > 0 && (
            <span className="text-xs bg-warning/15 text-warning px-1.5 py-0.5 rounded-full font-medium">{total} waiting</span>
          )
        )}
      </div>

      <div className="flex-1 overflow-y-auto px-4 py-3 space-y-4">
        <Body query={query} />
      </div>
    </div>
  )
}
