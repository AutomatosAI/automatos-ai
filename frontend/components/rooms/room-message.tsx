'use client'

/**
 * PRD-289 Wave 1 (US-108) — one message in a room: who wrote it (a name, and whether a person or an agent), when, the
 * message it answers, and its text, drawn with the chat's own markdown map (components/chatbot/markdown-components).
 * A removed message is one muted line with no author. A pending message is the person's own, being sent, or an
 * agent's reply being written; it gives way to the saved row (lib/rooms/pending.ts).
 */
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { Bot, CornerDownRight, Loader2, User } from 'lucide-react'
import { chatMarkdownComponents } from '@/components/chatbot/markdown-components'
import { formatAbsoluteDate, formatRelative } from '@/lib/format-relative'
import { initialsFor } from '@/lib/initials'
import { FORMER_MEMBER } from '@/lib/rooms/constants'
import type { AuthorKind, ReplyView, RoomMessageView } from '@/lib/rooms/message-view'
import { cn } from '@/lib/utils'

const KIND_LABELS: Readonly<Record<AuthorKind, string>> = { person: 'Person', agent: 'Agent', former: FORMER_MEMBER }
const WRITING = 'Writing…'
const SENDING = 'Sending…'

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

export function MessageBody({ view }: { view: RoomMessageView }) {
  if (!view.text && view.pending) {
    return (
      <p className="flex items-center gap-2 text-sm text-muted-foreground" role="status">
        <Loader2 aria-hidden className="h-3.5 w-3.5 animate-spin" />
        {WRITING}
      </p>
    )
  }
  return (
    <div className="space-y-2 break-words text-sm [overflow-wrap:anywhere]">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={chatMarkdownComponents}>
        {view.text}
      </ReactMarkdown>
    </div>
  )
}

export function RoomMessageItem({ view }: { view: RoomMessageView }) {
  if (view.removed) {
    return <li className="px-2 py-1 text-sm italic text-muted-foreground">{view.text}</li>
  }
  const kind = view.authorKind ?? 'former'
  const name = view.authorName ?? ''
  return (
    <li className={cn('flex gap-3 rounded-xl px-2 py-2', view.pending && 'opacity-80')} aria-busy={view.pending || undefined}>
      <AuthorMark kind={kind} name={name} />
      <div className="min-w-0 flex-1 space-y-1">
        <div className="flex flex-wrap items-baseline gap-x-2">
          <span className="text-sm font-semibold text-foreground">{view.mine ? `${name} (you)` : name}</span>
          {kind !== 'former' && (
            <span className={cn('text-xs', kind === 'agent' ? 'text-agent' : 'text-muted-foreground')}>{KIND_LABELS[kind]}</span>
          )}
          {view.pending && view.authorKind === 'person' ? (
            <span className="text-xs text-muted-foreground">{SENDING}</span>
          ) : (
            <MessageTime at={view.createdAt} />
          )}
        </div>
        {view.replyTo && <ReplyLine reply={view.replyTo} />}
        <MessageBody view={view} />
      </div>
    </li>
  )
}
