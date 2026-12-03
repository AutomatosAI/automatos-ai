'use client'

/**
 * PRD-291 §4.2 — the agent list (296 wide at 1280 and up): a link back to the Roster, a search box, the
 * count, New agent, and one row per agent, those that need attention first, then A to Z. Only the rows
 * scroll. It folds to a 48 strip; the choice is remembered in this browser, as the Studio rail's is.
 * `AgentListBody` (the search and the rows) is also the 1024 switcher's popover.
 */
import { useMemo, useState } from 'react'
import Link from 'next/link'
import { ChevronLeft, PanelLeftClose, PanelLeftOpen, Plus, Search } from 'lucide-react'
import useLocalStorageState from 'use-local-storage-state'

import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { NEW_AGENT_HREF, ROSTER_HREF } from '@/lib/agents/agent-address'
import {
  FOLD_LIST, LIST_FAILED, LIST_LABEL, NEW_AGENT, NO_MATCH, ROSTER_LINK, SEARCH_PLACEHOLDER, UNFOLD_LIST,
  VIEWER_CANNOT_CREATE, agentCount, matchCount,
} from './agent-page-copy'
import { listRows } from './agent-list-model'
import { AgentListRowView } from './agent-list-row'
import { cannotRunIds } from './cannot-run-model'
import type { AgentListData } from './use-agent-page-data'

/** Where the folded choice is kept (per browser, like the Studio rail's). */
export const LIST_FOLDED_KEY = 'automatos-agent-page-list-folded'

/**
 * PRD-291 US-406: the magnifier sits over the search box's left padding. The box (`Input`) has `backdrop-blur`,
 * which makes it a stacking context painted above an earlier positioned sibling of z-index auto, so without a
 * z-index of its own the icon was painted under the box and showed only as a blurred square.
 */
export const LIST_SEARCH_ICON_CLASS = 'pointer-events-none absolute left-2.5 top-2.5 z-10 h-4 w-4 text-muted-foreground'

export interface AgentListBodyProps {
  readonly data: AgentListData
  readonly openAgentId: number | null
  readonly pinnedIds: readonly number[]
  /** Called after a row is pressed. */
  readonly onOpen?: () => void
}

export function AgentListBody({ data, openAgentId, pinnedIds, onOpen }: AgentListBodyProps) {
  const [query, setQuery] = useState('')
  const cannotRun = useMemo(() => cannotRunIds(data.agents, data.cannotRunRead), [data.agents, data.cannotRunRead])
  const rows = useMemo(() => listRows(data.agents, { query, cannotRun, pinnedIds }), [data.agents, query, cannotRun, pinnedIds])
  const count = query.trim() ? matchCount(rows.length, data.agents.length) : agentCount(data.agents.length)
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="flex flex-col gap-2.5 border-b border-border px-3 pb-3">
        <label className="relative block">
          <span className="sr-only">{SEARCH_PLACEHOLDER}</span>
          <Search className={LIST_SEARCH_ICON_CLASS} aria-hidden="true" data-testid="agent-list-search-icon" />
          <Input value={query} onChange={(event) => setQuery(event.target.value)} placeholder={SEARCH_PLACEHOLDER}
            className="h-9 pl-8 text-sm" data-testid="agent-list-search" />
        </label>
        <span className="text-xs text-muted-foreground" role="status" data-testid="agent-list-count">{count}</span>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto p-2" data-testid="agent-list-rows">
        {data.failed && <p className="px-2 py-3 text-sm text-destructive" role="alert">{LIST_FAILED}</p>}
        {!data.failed && !data.loading && rows.length === 0 && <p className="px-2 py-3 text-sm text-muted-foreground">{NO_MATCH}</p>}
        <div className="flex flex-col gap-0.5">
          {rows.map((row) => (
            <AgentListRowView key={row.agent.id} row={row} open={row.agent.id === openAgentId} onOpen={onOpen} />
          ))}
        </div>
      </div>
    </div>
  )
}

export function NewAgentLink({ canEdit }: { readonly canEdit: boolean }) {
  if (!canEdit) {
    return (
      <Button type="button" size="sm" disabled title={VIEWER_CANNOT_CREATE}>
        <Plus className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />{NEW_AGENT}
      </Button>
    )
  }
  return (
    <Button asChild size="sm">
      <Link href={NEW_AGENT_HREF} data-testid="agent-list-new">
        <Plus className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />{NEW_AGENT}
      </Link>
    </Button>
  )
}

export interface AgentListProps extends AgentListBodyProps {
  readonly canEdit: boolean
  readonly className?: string
}

export function AgentList({ canEdit, className = 'flex', ...body }: AgentListProps) {
  const [folded, setFolded] = useLocalStorageState<boolean>(LIST_FOLDED_KEY, { defaultValue: false })
  if (folded) {
    return (
      <aside aria-label={LIST_LABEL} data-testid="agent-list-folded"
        className={`sticky top-0 h-full max-h-[100dvh] w-12 shrink-0 flex-col items-center border-r border-border pt-2.5 ${className}`}>
        <Button type="button" variant="ghost" size="icon" aria-label={UNFOLD_LIST} aria-expanded={false} onClick={() => setFolded(false)}>
          <PanelLeftOpen className="h-4 w-4" aria-hidden="true" />
        </Button>
      </aside>
    )
  }
  return (
    <aside aria-label={LIST_LABEL} data-testid="agent-list"
      className={`sticky top-0 h-full max-h-[100dvh] w-[296px] shrink-0 flex-col border-r border-border bg-background ${className}`}>
      <div className="flex items-center justify-between px-3 pb-2.5 pt-3.5">
        <Link href={ROSTER_HREF} className="inline-flex h-7 items-center gap-1.5 rounded-md px-1.5 text-sm text-muted-foreground hover:text-foreground">
          <ChevronLeft className="h-3.5 w-3.5" aria-hidden="true" />{ROSTER_LINK}
        </Link>
        <div className="flex items-center gap-1.5">
          <NewAgentLink canEdit={canEdit} />
          <Button type="button" variant="ghost" size="icon" aria-label={FOLD_LIST} aria-expanded onClick={() => setFolded(true)}>
            <PanelLeftClose className="h-4 w-4" aria-hidden="true" />
          </Button>
        </div>
      </div>
      <AgentListBody {...body} />
    </aside>
  )
}
