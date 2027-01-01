'use client'

import { forwardRef, useEffect, useLayoutEffect, useRef, type AnchorHTMLAttributes, type ReactNode, type RefObject } from 'react'
import Link from 'next/link'
import { AlertTriangle, Check, CheckCircle2, HelpCircle, XCircle, Clock, Minus, X, type LucideIcon } from 'lucide-react'

import { ReadOnlyLine } from '@/components/shared/page/read-only-line'
import type { PdlcAppState, PdlcCheckedState, PdlcVerdict } from '@/lib/api/pdlc-words'
import { cn } from '@/lib/utils'
import { FRONT_LINK } from './front-styles'
import { PartBoundary } from './part-boundary'

export { FRONT_LINK }

/** The size every button on these pages has: easy to hit with a thumb. */
export const FRONT_BUTTON = 'h-auto min-h-[44px] whitespace-normal rounded-lg px-[18px] py-2 text-[15px]'
export const FRONT_CARD = 'rounded-[10px] border border-border bg-card'
export const FRONT_LIST = `${FRONT_CARD} divide-y divide-border overflow-hidden`

type Tone = 'good' | 'bad' | 'warn' | 'quiet'

const TONE_TEXT: Readonly<Record<Tone, string>> = {
  good: 'text-success',
  bad: 'text-destructive',
  warn: 'text-warning',
  quiet: 'text-muted-foreground',
}

interface Look {
  readonly icon: LucideIcon
  readonly tone: Tone
}

const VERDICT_LOOK: Readonly<Record<PdlcVerdict, Look>> = {
  safe: { icon: CheckCircle2, tone: 'good' },
  not_yet: { icon: XCircle, tone: 'bad' },
  checking: { icon: Clock, tone: 'quiet' },
  could_not_check: { icon: HelpCircle, tone: 'warn' },
  finished: { icon: CheckCircle2, tone: 'good' },
  stopped: { icon: Minus, tone: 'quiet' },
}

const APP_LOOK: Readonly<Record<PdlcAppState, Look>> = {
  working: { icon: CheckCircle2, tone: 'good' },
  failing: { icon: XCircle, tone: 'bad' },
  checking: { icon: Clock, tone: 'warn' },
  not_checked: { icon: HelpCircle, tone: 'quiet' },
}

const CHECKED_LOOK: Readonly<Record<PdlcCheckedState, Look>> = {
  ok: { icon: Check, tone: 'good' },
  bad: { icon: X, tone: 'bad' },
  note: { icon: AlertTriangle, tone: 'warn' },
  unknown: { icon: HelpCircle, tone: 'quiet' },
}

/** A state this build doesn't know yet (a newer server) is drawn quietly: its words still say what it is. */
const PLAIN_LOOK: Look = { icon: Minus, tone: 'quiet' }

function LookIcon({ look, className }: { readonly look: Look | undefined; readonly className: string }) {
  const { icon: Icon, tone } = look ?? PLAIN_LOOK
  return <Icon className={cn('shrink-0', TONE_TEXT[tone], className)} strokeWidth={1.8} aria-hidden="true" />
}

export function VerdictIcon({ verdict, className = 'h-[26px] w-[26px]' }: { readonly verdict: PdlcVerdict; readonly className?: string }) {
  return <LookIcon look={VERDICT_LOOK[verdict]} className={className} />
}

export function AppStateIcon({ state }: { readonly state: PdlcAppState }) {
  return <LookIcon look={APP_LOOK[state]} className="h-[18px] w-[18px]" />
}

export function CheckedIcon({ state }: { readonly state: PdlcCheckedState }) {
  return <LookIcon look={CHECKED_LOOK[state]} className="h-[22px] w-[22px]" />
}

/** The colour of a verdict's own words. Yellow can't be read as text on a light page, so its icon carries it. */
export function verdictText(verdict: PdlcVerdict): string {
  const tone = VERDICT_LOOK[verdict]?.tone
  return tone === 'good' || tone === 'bad' ? TONE_TEXT[tone] : 'text-foreground'
}

const VERDICT_BOX: Readonly<Record<Tone, string>> = {
  good: 'border-success/50 bg-success/10',
  bad: 'border-destructive/50 bg-destructive/10',
  warn: 'border-warning/50 bg-warning/10',
  quiet: 'border-border bg-card',
}

export function verdictBox(verdict: PdlcVerdict): string {
  return VERDICT_BOX[VERDICT_LOOK[verdict]?.tone ?? 'quiet']
}

/** The one column these pages are written in. */
export function FrontColumn({ children, className }: { readonly children: ReactNode; readonly className?: string }) {
  return <div className={cn('flex min-w-0 max-w-[900px] flex-col gap-8 py-2 pb-24 text-[15px] leading-normal text-foreground sm:py-4 sm:pb-24', className)}>{children}</div>
}

export interface FrontSectionProps {
  readonly title: string
  readonly children: ReactNode
  readonly label?: string
  /** Drawn beside the title: what adds something to the part. */
  readonly action?: ReactNode
}

export function FrontSection({ title, children, label, action }: FrontSectionProps) {
  const heading = <h2 className="font-serif text-[22px] font-medium leading-tight">{title}</h2>
  return (
    <section aria-label={label ?? title} className="flex min-w-0 flex-col gap-3.5">
      {action ? <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2">{heading}{action}</div> : heading}
      {children}
    </section>
  )
}

export interface ClosedPartProps {
  readonly title: string
  readonly children: ReactNode
  /** Opens it when this turns true: something in it was asked for elsewhere on the page. */
  readonly open?: boolean
  /** Called when it is opened or closed. */
  readonly onOpen?: (open: boolean) => void
  /** The heading it stands for on its page. */
  readonly level?: 2 | 3
}

/** A part that is closed until someone wants it, under a plain title. */
export function ClosedPart({ title, children, open = false, onOpen, level = 2 }: ClosedPartProps) {
  const Title = level === 2 ? 'h2' : 'h3'
  const part = useRef<HTMLDetailsElement>(null)
  // Before other effects: what is inside a closed part can't take the keyboard.
  useLayoutEffect(() => {
    if (open && part.current) part.current.open = true
  }, [open])
  return (
    <details
      ref={part}
      onToggle={(event) => onOpen?.(event.currentTarget.open)}
      className="min-w-0 rounded-[10px] border border-border px-4 py-3 sm:px-6 sm:py-4"
    >
      <summary className="min-h-[28px] cursor-pointer rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring">
        <Title className="inline !font-sans text-[15px] font-normal tracking-normal">{title}</Title>
      </summary>
      <div className="mt-4 min-w-0 space-y-4">{children}</div>
    </details>
  )
}

export const ENGINEERS = 'Details for engineers'

/** The technical half of a page. Its words (commits, branches, sandboxes) are used nowhere else on it. */
export function EngineersPart(props: Omit<ClosedPartProps, 'title'>) {
  return <ClosedPart {...props} title={ENGINEERS}><PartBoundary>{props.children}</PartBoundary></ClosedPart>
}

/**
 * What a screen reader is told when it changes. The line is there, empty, before there is anything to say: only what is
 * added to a line it knows already is read aloud. Empty, it takes no room on the page.
 */
export function SaidLine({ children, className }: { readonly children: ReactNode; readonly className?: string }) {
  return <div role="status" className={cn('empty:sr-only', className)}>{children}</div>
}

export const VIEW_ONLY = 'You can look here, but not start or approve anything. Ask an owner or admin for editor access.'

export function ViewOnlyLine() {
  return <ReadOnlyLine label={VIEW_ONLY} />
}

/** Checks run on machines this installation may have switched off. Then nothing here can be checked, and it says so. */
export function ChecksOffNote({ enabled }: { readonly enabled: boolean | undefined }) {
  if (enabled !== false) return null
  return (
    <p role="note" className="rounded-[10px] border border-warning/50 bg-warning/10 px-4 py-3">
      Checks are switched off on this installation, so nothing can be tested or built until its operator switches them on.
    </p>
  )
}

export function QuietLink({ href, children }: { readonly href: string; readonly children: ReactNode }) {
  return (
    <Link href={href} className={cn('inline-flex min-h-[44px] items-center self-start', FRONT_LINK)}>
      {children}
    </Link>
  )
}

/** A link out of Automatos, which says to a screen reader that it opens beside this page. */
export const NewTabLink = forwardRef<HTMLAnchorElement, AnchorHTMLAttributes<HTMLAnchorElement>>(function NewTabLink({ children, ...rest }, ref) {
  return <a ref={ref} {...rest} target="_blank" rel="noopener noreferrer">{children}<span className="sr-only"> (opens in a new tab)</span></a>
})

/** Moves the keyboard, and a screen reader, to the page's title when `step` changes. Never when the page opens. */
export function useTitleFocus(step: unknown): RefObject<HTMLDivElement> {
  const ref = useRef<HTMLDivElement>(null)
  const last = useRef(step)
  useEffect(() => {
    if (last.current === step) return
    last.current = step
    const title = ref.current?.querySelector<HTMLElement>('h1')
    if (!title) return
    title.tabIndex = -1
    title.focus()
  }, [step])
  return ref
}
