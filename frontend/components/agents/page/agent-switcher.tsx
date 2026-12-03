'use client'

/**
 * PRD-290 §4.9 — the agent list on narrower screens.
 * - From 768 to 1279 (the 1024 frame): a bar above the head, "Roster / <open agent> ▾", whose button opens
 *   the list (search and rows) in a popover; New agent sits in it too.
 * - Below 768 (the 390 frame): a back arrow to the Roster and the open agent's name. The Roster is where
 *   another agent is chosen on a phone.
 */
import { useState } from 'react'
import Link from 'next/link'
import { ArrowLeft, ChevronDown } from 'lucide-react'

import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { ROSTER_HREF } from '@/lib/agents/agent-address'
import { BACK_TO_ROSTER, ROSTER_LINK, SWITCH_AGENT, agentCount } from './agent-page-copy'
import { AgentListBody, NewAgentLink } from './agent-list'
import type { AgentListBodyProps } from './agent-list'

export interface AgentSwitcherProps extends Omit<AgentListBodyProps, 'onOpen'> {
  /** The open agent's name, or "New agent" on the form. */
  readonly title: string
  readonly canEdit: boolean
}

function PhoneBar({ title }: { readonly title: string }) {
  return (
    <div className="flex h-12 items-center gap-2 border-b border-border px-2 md:hidden" data-testid="agent-phone-bar">
      <Link href={ROSTER_HREF} aria-label={BACK_TO_ROSTER} className="grid h-10 w-10 place-items-center rounded-lg text-foreground hover:bg-secondary">
        <ArrowLeft className="h-5 w-5" aria-hidden="true" />
      </Link>
      <span className="min-w-0 flex-1 truncate text-sm font-medium">{title}</span>
    </div>
  )
}

export function AgentSwitcher({ title, canEdit, ...body }: AgentSwitcherProps) {
  const [open, setOpen] = useState(false)
  return (
    <>
      <PhoneBar title={title} />
      <div className="hidden items-center gap-2 border-b border-border px-4 py-2.5 md:flex md:px-10 xl:hidden" data-testid="agent-switcher">
        <Link href={ROSTER_HREF} className="text-sm text-muted-foreground hover:text-foreground">{ROSTER_LINK}</Link>
        <span className="text-xs text-muted-foreground" aria-hidden="true">/</span>
        <Popover open={open} onOpenChange={setOpen}>
          <PopoverTrigger asChild>
            <button type="button" aria-haspopup="listbox" aria-label={`${SWITCH_AGENT}: ${title}`}
              className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-border bg-secondary px-2.5 text-sm font-medium text-foreground">
              {title}
              <ChevronDown className="h-3.5 w-3.5 text-muted-foreground" aria-hidden="true" />
            </button>
          </PopoverTrigger>
          <PopoverContent align="start" className="flex max-h-[70vh] w-[320px] flex-col p-0 pt-3">
            <AgentListBody {...body} onOpen={() => setOpen(false)} />
            <div className="border-t border-border p-2">
              <NewAgentLink canEdit={canEdit} />
            </div>
          </PopoverContent>
        </Popover>
        <span className="text-xs text-muted-foreground">{SWITCH_AGENT} · {agentCount(body.data.agents.length)}</span>
      </div>
    </>
  )
}
