'use client'

/**
 * PRD-315 5.1, 5.5: the small menu of one chat: Rename and Delete, and for the open chat in Studio's bar its ID to
 * copy, which used to stand in the bar itself. It is not modal, so the dialog an item opens takes the keyboard
 * cleanly.
 */
import { useRef } from 'react'
import { Copy, MoreHorizontal, Pencil, Trash2 } from 'lucide-react'
import { toast } from 'sonner'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { FOCUS_RING, TOUCH_TARGET } from '@/components/shared/fold/chips'
import { cn, copyToClipboard } from '@/lib/utils'
import type { ThreadActions, ThreadRef } from './use-thread-actions'

const ITEM = cn('gap-2 text-[13px]', TOUCH_TARGET)
const ICON = 'h-3.5 w-3.5'

export interface ThreadMenuProps {
  readonly thread: ThreadRef
  readonly ask: ThreadActions['ask']
  /** Offers the chat's ID: the open chat's menu in the bar. */
  readonly withId?: boolean
  readonly className?: string
}

async function copyId(chatId: string): Promise<void> {
  if (await copyToClipboard(chatId)) toast.success('Chat ID copied')
  else toast.error('The chat ID could not be copied')
}

export function ThreadMenu({ thread, ask, withId = false, className }: ThreadMenuProps) {
  const trigger = useRef<HTMLButtonElement>(null)
  return (
    <DropdownMenu modal={false}>
      <DropdownMenuTrigger asChild>
        <button
          ref={trigger}
          type="button"
          aria-label={`Options for ${thread.title}`}
          title="Options"
          className={cn(
            'inline-flex h-[22px] w-[22px] shrink-0 items-center justify-center rounded-md border-0 bg-transparent text-muted-foreground hover:bg-secondary hover:text-foreground',
            '[@media(pointer:coarse)]:h-11 [@media(pointer:coarse)]:w-11',
            FOCUS_RING,
            className,
          )}
        >
          <MoreHorizontal aria-hidden className="h-4 w-4" />
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        <DropdownMenuItem className={ITEM} onSelect={() => ask('rename', thread, trigger.current)}>
          <Pencil aria-hidden className={ICON} />
          Rename
        </DropdownMenuItem>
        {withId && (
          <DropdownMenuItem className={ITEM} onSelect={() => void copyId(thread.id)}>
            <Copy aria-hidden className={ICON} />
            Copy chat ID
          </DropdownMenuItem>
        )}
        <DropdownMenuItem className={cn(ITEM, 'text-destructive')} onSelect={() => ask('delete', thread, trigger.current)}>
          <Trash2 aria-hidden className={ICON} />
          Delete
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
