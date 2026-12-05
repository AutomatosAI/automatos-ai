'use client'

/**
 * PRD-291 §4.2 — the tab row (44 high): General, Persona, Capabilities, Model, Tools, Heartbeat, Activity,
 * each a link to its address. A tab with unsaved changes carries a dot (and says so to a screen reader).
 * On a narrow screen the row scrolls sideways and the open tab scrolls into view (§4.9).
 */
import { useEffect, useRef } from 'react'
import type { MouseEvent } from 'react'
import Link from 'next/link'

import { AGENT_PAGE_TABS, agentHref } from '@/lib/agents/agent-address'
import type { AgentPageTab } from '@/lib/agents/agent-address'
import { cn } from '@/lib/utils'
import { AGENT_SECTIONS, AGENT_TAB_LABELS, UNSAVED_MARK } from './agent-page-copy'

/**
 * PRD-291 US-406: a focus ring for keyboard focus only. The links carried no focus style of their own, so the ring
 * seen after a click was the browser's own default focus outline. `outline-none` removes that outline (whatever
 * rule draws it), and the page draws its own ring on `:focus-visible` only, inset so the row's scroll box does not
 * clip it.
 */
export const TAB_FOCUS_CLASS = 'outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring'

/**
 * A tab opened with a pointer does not keep focus, so it shows no ring in any browser. The press itself is left
 * alone: focus leaves the field the person was in as usual (the Tags field keeps what was typed when it loses
 * focus), and the link can still be dragged. Only a mouse or a pen gives focus up. The click's `pointerType` says
 * which: `'touch'` (a tap) and `''` (a click made by the keyboard or by assistive technology) keep focus on the
 * tab, so Tab, Shift+Tab, Enter and a screen reader's activation work as before. A browser whose click carries
 * no `pointerType` falls back to `detail`: more than 0 for a pointer, 0 for the keyboard.
 */
const POINTERS_THAT_DROP_FOCUS: readonly string[] = ['mouse', 'pen']

export function dropPointerFocus(event: MouseEvent<HTMLAnchorElement>): void {
  const pointer = (event.nativeEvent as Partial<PointerEvent>).pointerType
  const byPointer = pointer ? POINTERS_THAT_DROP_FOCUS.includes(pointer) : event.detail > 0
  if (byPointer) event.currentTarget.blur()
}

export interface AgentTabRowProps {
  readonly agentId: number
  readonly tab: AgentPageTab
  /** The ids of the tabs with unsaved changes (the page draft's dirty areas). */
  readonly dirtyTabs: readonly string[]
}

export function AgentTabRow({ agentId, tab, dirtyTabs }: AgentTabRowProps) {
  const openRef = useRef<HTMLAnchorElement>(null)
  useEffect(() => {
    openRef.current?.scrollIntoView?.({ block: 'nearest', inline: 'nearest' })
  }, [tab])
  return (
    <nav aria-label={AGENT_SECTIONS} data-testid="agent-tab-row"
      className="flex h-11 shrink-0 gap-1 overflow-x-auto border-b border-border px-4 md:px-10">
      {AGENT_PAGE_TABS.map((id) => {
        const open = id === tab
        const dirty = dirtyTabs.includes(id)
        return (
          <Link key={id} ref={open ? openRef : undefined} href={agentHref(agentId, id)}
            aria-current={open ? 'page' : undefined} data-tab={id} data-dirty={dirty ? 'true' : undefined}
            onClick={dropPointerFocus}
            className={cn('inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap px-3 text-sm no-underline', TAB_FOCUS_CLASS,
              open ? 'font-medium text-foreground shadow-[inset_0_-2px_0_hsl(var(--foreground))]' : 'text-muted-foreground hover:text-foreground')}>
            {AGENT_TAB_LABELS[id]}
            {dirty && (
              <>
                <span className="h-1.5 w-1.5 rounded-full bg-warning" aria-hidden="true" />
                <span className="sr-only">{UNSAVED_MARK}</span>
              </>
            )}
          </Link>
        )
      })}
    </nav>
  )
}
