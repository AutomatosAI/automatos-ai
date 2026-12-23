'use client'

/**
 * One chat in Studio's threads panel: a button that opens it, and beside it (never inside it) its menu and, for an
 * open chat, Close. Both show on hover, on keyboard focus and always on a touch screen.
 */
import { X } from 'lucide-react'
import { TOUCH_TARGET } from '@/components/shared/fold/chips'
import { cn } from '@/lib/utils'
import { ThreadMenu } from './thread-menu'
import type { ThreadActions, ThreadRef } from './use-thread-actions'

/** The panel clips what hangs outside it, so the ring sits inside the row. */
export const INSET_FOCUS_RING = 'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring'

export interface ThreadRowProps {
  readonly thread: ThreadRef
  readonly active: boolean
  readonly opening: boolean
  /** A word beside the title: Auto's own thread, or an open chat with something new. */
  readonly mark?: string
  readonly unread?: boolean
  /** When it started, in short. */
  readonly when?: string
  readonly onOpen: () => void
  readonly ask: ThreadActions['ask']
  readonly onClose?: () => void
}

export function ThreadRow({ thread, active, opening, mark, unread = false, when, onOpen, ask, onClose }: ThreadRowProps) {
  const { title } = thread
  return (
    <div className={cn('sh-chat-thread group shrink-0 !gap-0.5 !p-0 !pr-1', active && 'active', opening && 'opening')}>
      <button
        type="button"
        aria-current={active || undefined}
        aria-busy={opening || undefined}
        title={title}
        onClick={onOpen}
        className={cn(
          'flex min-w-0 flex-1 cursor-pointer items-center gap-[7px] rounded-[5px] border-0 bg-transparent py-1.5 pl-2 text-left',
          INSET_FOCUS_RING,
          TOUCH_TARGET,
        )}
      >
        <span className={cn('sh-chat-thread-dot', active || unread ? 'warn' : 'ok')} aria-hidden />
        <span className="sh-chat-thread-title">{title}</span>
        {mark && <span className="sh-chat-pill brand">{mark}</span>}
        {(when || opening) && <span className="sh-chat-thread-ts">{opening ? '…' : when}</span>}
      </button>
      <ThreadMenu
        thread={thread}
        ask={ask}
        className="opacity-0 group-focus-within:opacity-100 group-hover:opacity-100 data-[state=open]:opacity-100 [@media(pointer:coarse)]:opacity-100"
      />
      {onClose && (
        <button
          type="button"
          className="sh-chat-thread-close !ml-0 shrink-0 [@media(pointer:coarse)]:!h-11 [@media(pointer:coarse)]:!w-11 [@media(pointer:coarse)]:!opacity-100"
          aria-label={`Close ${title}`}
          title="Close tab"
          onClick={onClose}
        >
          <X aria-hidden style={{ width: 11, height: 11 }} />
        </button>
      )}
    </div>
  )
}
