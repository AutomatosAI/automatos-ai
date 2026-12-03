'use client'

/**
 * PRD-286 Wave 3 (US-301, US-302) — the agent Tools tab: one component for the create modal, the
 * configuration modal and the configuration page, which each kept their own copy before.
 *
 * - The workspace's connected apps, with tick boxes; a tick is the app's id in the form's
 *   `tool_ids` (agent-tool.ts says which id).
 * - This agent's apps that are not connected: ticked as they are, marked "Not connected", each
 *   with Connect; they can be unticked.
 * - "Search apps to connect": catalogue matches that are not connected, each with Connect.
 * - Connect (owner or admin only; anyone else reads who can) opens the sign-in in a window. When
 *   it worked the app joins the connected list ticked, and one line says it is connected for the
 *   whole workspace. A blocked window asks for pop-ups; the page never navigates away, so the
 *   unsaved form around the tab is kept.
 */
import { useCallback, useId, useRef } from 'react'
import { Search } from 'lucide-react'

import { ConnectControl } from '@/components/tools/connect-control'
import { useCanConnectApps } from '@/components/tools/use-tools-connect'
import { Input } from '@/components/ui/input'
import { cn } from '@/lib/utils'
import type { AgentAssignedTool, PickerApp } from './agent-tool'
import { NO_APPS_CONNECTED, SEARCH_PLACEHOLDER } from './picker-copy'
import { AppTickRow } from './picker-rows'
import { PickerNoticeLine, SearchResults } from './picker-search-results'
import { usePickerConnect } from './use-picker-connect'
import { usePickerLists } from './use-picker-lists'
import { usePickerSearch } from './use-picker-search'

/** A change to the form's ids, worked out from what they are when it lands (a connect is asynchronous). */
export type IdsUpdater = (ids: readonly number[]) => number[]
export type ToolIdsUpdate = (update: IdsUpdater) => void

export interface AgentToolsPickerProps {
  /** The ids ticked in the form (`tool_ids`). */
  readonly selectedIds: readonly number[]
  readonly onChange: ToolIdsUpdate
  /** The agent's assigned apps from its read; none for a new agent. */
  readonly agentTools?: readonly AgentAssignedTool[]
  /** Three columns on a wide screen (the configuration page); two otherwise. */
  readonly wide?: boolean
  /** A viewer's read: every tick box is disabled and nothing is hidden. */
  readonly readOnly?: boolean
}

const NO_TOOLS: readonly AgentAssignedTool[] = []

export function toggledIds(ids: readonly number[], id: number): number[] {
  return ids.includes(id) ? ids.filter((value) => value !== id) : [...ids, id]
}

export function withId(ids: readonly number[], id: number): number[] {
  return ids.includes(id) ? [...ids] : [...ids, id]
}

/** Connect, wired to this tab: the id to tick is remembered per app when its connect starts. */
function useTickingConnect(onChange: ToolIdsUpdate) {
  const startedIds = useRef(new Map<string, number>())
  const onConnected = useCallback((app: string) => {
    const id = startedIds.current.get(app)
    if (id !== undefined) onChange((ids) => withId(ids, id))
  }, [onChange])
  const control = usePickerConnect(onConnected)
  const { connect: start } = control
  const connect = useCallback((app: PickerApp) => {
    // Known and accepted: if this tab unmounts while the sign-in window is open (the person opens
    // another tab of the agent form), the connect settles nowhere, so the app ends up connected
    // for the workspace but not ticked for this agent.
    startedIds.current = new Map(startedIds.current).set(app.name, app.id)
    start(app)
  }, [start])
  return { ...control, connect }
}

function LoadingRows() {
  return (
    <div className="grid grid-cols-2 gap-4" data-testid="picker-loading">
      <div className="h-10 bg-secondary/20 animate-pulse rounded" />
      <div className="h-10 bg-secondary/20 animate-pulse rounded" />
    </div>
  )
}

export function AgentToolsPicker({ selectedIds, onChange, agentTools = NO_TOOLS, wide = false, readOnly = false }: AgentToolsPickerProps) {
  const baseId = useId()
  const lists = usePickerLists(agentTools)
  const search = usePickerSearch(lists.listedNames)
  const permission = useCanConnectApps()
  const { connecting, connect, notice, clearNotice } = useTickingConnect(onChange)
  const toggle = useCallback((app: PickerApp) => {
    clearNotice()
    onChange((ids) => toggledIds(ids, app.id))
  }, [onChange, clearNotice])
  const { setSearch } = search
  const typeSearch = useCallback((value: string) => {
    clearNotice()
    setSearch(value)
  }, [setSearch, clearNotice])

  const isExpired = (app: PickerApp) => lists.expiredNames.has(app.name.toUpperCase())
  const connectFor = (app: PickerApp) => (
    <ConnectControl
      label={app.displayName}
      permission={permission}
      connecting={connecting === app.name}
      busy={connecting !== null}
      onConnect={() => connect(app)}
      className="h-7 text-xs px-2"
      reconnect={isExpired(app)}
    />
  )
  const rows = [...lists.connected, ...lists.notConnected]
  const notConnected = new Set(lists.notConnected.map((app) => app.name))

  return (
    <div className="space-y-4" data-testid="agent-tools-picker">
      <div className="relative">
        <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
        <Input
          value={search.search}
          onChange={(event) => typeSearch(event.target.value)}
          placeholder={SEARCH_PLACEHOLDER}
          aria-label={SEARCH_PLACEHOLDER}
          className="pl-9"
        />
      </div>
      <SearchResults search={search} connectFor={connectFor} />
      <PickerNoticeLine notice={notice} />
      {lists.loading ? <LoadingRows /> : rows.length === 0 ? (
        <p className="text-sm text-muted-foreground py-4" data-testid="picker-empty">{NO_APPS_CONNECTED}</p>
      ) : (
        <div className={cn('grid grid-cols-1 md:grid-cols-2 gap-4', wide && 'lg:grid-cols-3')}>
          {rows.map((app) => (
            <AppTickRow
              key={`${app.name}-${app.id}`}
              app={app}
              inputId={`${baseId}-tool-${app.id}`}
              checked={selectedIds.includes(app.id)}
              onToggle={toggle}
              disabled={readOnly}
              notConnected={notConnected.has(app.name)}
              expired={isExpired(app)}
              connect={notConnected.has(app.name) ? connectFor(app) : undefined}
            />
          ))}
        </div>
      )}
    </div>
  )
}
