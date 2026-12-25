'use client'

/**
 * PRD-289 Wave 1 (US-108) — one message in a room: who wrote it (a name, and whether a person or an agent), when, the
 * message it answers, and its text, drawn with the chat's own markdown map (components/chatbot/markdown-components).
 * A removed message is one muted line with no author. A pending message is the person's own, being sent, or an
 * agent's reply being written; it gives way to the saved row (lib/rooms/pending.ts).
 *
 * The room draws again on every chunk of a reply. A message's body is memoised, so only the reply being written has its
 * markdown read again; the row around it is not, so "2 minutes ago" keeps up.
 */
import { memo } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Bot, ChevronRight, CornerDownRight, ListChecks, Loader2, User } from 'lucide-react'
import { chatMarkdownComponents } from '@/components/chatbot/markdown-components'
import { ReasoningBlock } from '@/components/chatbot/reasoning-block'
import { GrillMeCard } from '@/components/chatbot/grill-me-card'
import { ReceiptsBlock } from '@/components/chatbot/receipts-block'
import { formatAbsoluteDate, formatRelative } from '@/lib/format-relative'
import { initialsFor } from '@/lib/initials'
import { FORMER_MEMBER } from '@/lib/rooms/constants'
import type { AuthorKind, ReplyView, RoomMessageView } from '@/lib/rooms/message-view'
import type { Receipt } from '@/types'
import { cn } from '@/lib/utils'

const KIND_LABELS: Readonly<Record<AuthorKind, string>> = { person: 'Person', agent: 'Agent', former: FORMER_MEMBER }
const WRITING = 'Writing…'
const SENDING = 'Sending…'
const REMARK_PLUGINS = [remarkGfm]

function AuthorMark({ kind, name }: { kind: AuthorKind; name: string }) {
  const base = 'flex h-8 w-8 shrink-0 items-center justify-center rounded-full text-xs font-semibold'
  if (kind === 'agent') {
    return <span aria-hidden className={cn(base, 'bg-agent/10 text-agent')}><Bot className="h-4 w-4" /></span>
  }
  if (kind === 'former') {
    return <span aria-hidden className={cn(base, 'bg-muted text-muted-foreground')}><User className="h-4 w-4" /></span>
  }
  return <span aria-hidden className={cn(base, 'bg-primary/10 text-primary')}>{initialsFor(name, null)}</span>
}

function ReplyLine({ reply }: { reply: ReplyView }) {
  const said = reply.authorName ? `${reply.authorName}${reply.preview ? `: ${reply.preview}` : ''}` : reply.preview
  return (
    <p className="flex min-w-0 items-center gap-1 text-xs text-muted-foreground">
      <CornerDownRight aria-hidden className="h-3 w-3 shrink-0" />
      <span className="truncate">{said ? `Answers ${said}` : 'Answers an earlier message'}</span>
    </p>
  )
}

export function MessageTime({ at }: { at: string | null }) {
  if (!at) return null
  return (
    <time dateTime={at} title={formatAbsoluteDate(at)} className="text-xs text-muted-foreground">
      {formatRelative(at)}
    </time>
  )
}

function WorkingNotesBlock({ lines, streaming }: { lines: readonly string[]; streaming: boolean }) {
  if (lines.length === 0) return null
  if (streaming) {
    return (
      <div
        role="status"
        className="space-y-1 rounded-lg border border-border/40 bg-secondary/20 px-2.5 py-1.5 text-xs text-muted-foreground"
        data-testid="room-working-notes"
      >
        <div className="flex items-center gap-1.5 font-medium text-foreground">
          <Loader2 aria-hidden className="h-3 w-3 animate-spin text-primary/70" />
          Working…
        </div>
        <ul className="space-y-0.5 pl-4 text-muted-foreground/90">
          {lines.map((line, index) => (
            <li key={index} className="list-disc break-words">
              {line}
            </li>
          ))}
        </ul>
      </div>
    )
  }
  return (
    <details
      className="group/notes rounded-lg border border-border/40 bg-secondary/20 text-xs"
      data-testid="room-working-notes"
    >
      <summary className="flex cursor-pointer list-none items-center gap-1.5 px-2 py-1 text-muted-foreground [&::-webkit-details-marker]:hidden">
        <ListChecks aria-hidden className="h-3.5 w-3.5 text-primary/60" />
        <span>Working notes ({lines.length})</span>
        <ChevronRight aria-hidden className="ml-auto h-3 w-3 transition-transform group-open/notes:rotate-90" />
      </summary>
      <ul className="max-h-64 space-y-1 overflow-y-auto px-2.5 pb-2 pl-6 text-muted-foreground/90">
        {lines.map((line, index) => (
          <li key={index} className="list-disc break-words">
            {line}
          </li>
        ))}
      </ul>
    </details>
  )
}

/** By its text alone: a message read from the server again is a new object with the same words. */
const RoomMarkdown = memo(function RoomMarkdown({ text }: { text: string }) {
  return (
    <ReactMarkdown remarkPlugins={REMARK_PLUGINS} components={chatMarkdownComponents}>
      {text}
    </ReactMarkdown>
  )
})

export const MessageBody = memo(function MessageBody({ view }: { view: RoomMessageView }) {
  const showSpinner = !view.text && view.pending && !view.reasoning && view.narration.length === 0
  return (
    <div className="space-y-2">
      {view.reasoning && (
        <ReasoningBlock text={view.reasoning} streaming={view.pending} answerStarted={Boolean(view.text)} />
      )}
      {view.narration.length > 0 && (
        <WorkingNotesBlock lines={view.narration} streaming={view.pending && !view.text} />
      )}
      {view.receipts !== undefined && (
        <ReceiptsBlock
          receipts={view.receipts as Receipt[]}
          above={view.receiptsAbove as string[] | undefined}
        />
      )}
      {showSpinner ? (
        <p className="flex items-center gap-2 text-sm text-muted-foreground" role="status">
          <Loader2 aria-hidden className="h-3.5 w-3.5 animate-spin" />
          {WRITING}
        </p>
      ) : view.text ? (
        <div className="space-y-2 break-words text-sm [overflow-wrap:anywhere]">
          <RoomMarkdown text={view.text} />
        </div>
      ) : null}
    </div>
  )
})

/** PRD-306: what a room gives an interview card: a name for `user:<id>`, and, for a member who may post, the way to
 * send the answers on as their own message (false when nothing was sent). */
export interface RoomInterviews {
  readonly nameOf: (answeredBy: string) => string
  readonly send?: (view: RoomMessageView, followUp: string) => Promise<boolean>
  /** Another person answered first: the room's messages are read again. */
  readonly onStale: () => void
}

/** The interview a message carries, on a message drawn whole and on an ask's or an answer's line. */
export function RoomInterviewCard({ view, interviews }: { view: RoomMessageView; interviews?: RoomInterviews }) {
  if (!view.grillMe || !interviews) return null
  const { nameOf, onStale, send } = interviews
  return (
    <GrillMeCard
      card={view.grillMe}
      nameOf={nameOf}
      onStale={onStale}
      send={send ? (followUp) => send(view, followUp) : undefined}
    />
  )
}

export interface RoomMessageItemProps {
  readonly view: RoomMessageView
  readonly interviews?: RoomInterviews
  readonly canPost?: boolean
  readonly onReply?: (view: RoomMessageView) => void
}

export function RoomMessageItem({ view, interviews, canPost = false, onReply }: RoomMessageItemProps) {
  if (view.removed) {
    return <li className="px-2 py-1 text-sm italic text-muted-foreground">{view.text}</li>
  }
  const kind = view.authorKind ?? 'former'
  const name = view.authorName ?? ''
  const showReply = canPost && Boolean(onReply) && !view.pending
  return (
    <li className={cn('flex gap-3 rounded-xl px-2 py-2', view.pending && 'opacity-80')} aria-busy={view.pending || undefined}>
      <AuthorMark kind={kind} name={name} />
      <div className="min-w-0 flex-1 space-y-1">
        <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
          <span className="text-sm font-semibold text-foreground">{view.mine ? `${name} (you)` : name}</span>
          {kind !== 'former' && (
            <span className={cn('text-xs', kind === 'agent' ? 'text-agent' : 'text-muted-foreground')}>{KIND_LABELS[kind]}</span>
          )}
          {view.pending && view.authorKind === 'person' ? (
            <span className="text-xs text-muted-foreground">{SENDING}</span>
          ) : (
            <MessageTime at={view.createdAt} />
          )}
          {showReply && onReply && (
            <button
              type="button"
              aria-label={`Reply to ${name || FORMER_MEMBER}`}
              onClick={() => onReply(view)}
              className={cn(
                'rounded px-1.5 py-0.5 text-xs font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring',
                kind === 'agent'
                  ? 'bg-agent/10 text-agent hover:bg-agent/20'
                  : 'text-muted-foreground hover:bg-muted hover:text-foreground',
              )}
            >
              Reply
            </button>
          )}
        </div>
        {view.replyTo && <ReplyLine reply={view.replyTo} />}
        <MessageBody view={view} />
        <RoomInterviewCard view={view} interviews={interviews} />
      </div>
    </li>
  )
}
