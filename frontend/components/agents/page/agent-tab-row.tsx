'use client'

/**
 * PRD-290 §4.2 — the tab row (44 high): General, Persona, Capabilities, Model, Tools, Heartbeat, Activity,
 * each a link to its address. A tab with unsaved changes carries a dot (and says so to a screen reader).
 * On a narrow screen the row scrolls sideways and the open tab scrolls into view (§4.9).
 */
import { useEffect, useRef } from 'react'
import Link from 'next/link'

import { AGENT_PAGE_TABS, agentHref } from '@/lib/agents/agent-address'
import type { AgentPageTab } from '@/lib/agents/agent-address'
import { cn } from '@/lib/utils'
import { AGENT_SECTIONS, AGENT_TAB_LABELS, UNSAVED_MARK } from './agent-page-copy'

export interface AgentTabRowProps {
  readonly agentId: number
  readonly tab: AgentPageTab
  readonly dirtyTabs: readonly AgentPageTab[]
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
            className={cn('inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap px-3 text-sm no-underline',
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
