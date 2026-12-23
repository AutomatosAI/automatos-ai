'use client'

/**
 * PRD-286 Wave 3 (US-301, US-302) — the agent Tools tab: one component, drawn by the agent page's Tools tab
 * (PRD-291), where three agent screens each kept their own copy before.
 *
 * - The workspace's connected apps, with tick boxes; a tick is the app's id in the form's
 *   `tool_ids` (agent-tool.ts says which id). The agent's own are first; the rest are in a card that
 *   starts closed (PRD-315 6.4, picker-app-lists.tsx).
 * - This agent's apps that are not connected: ticked as they are, marked "Not connected", each
 *   with Connect; they can be unticked.
 * - "Search apps to connect": catalogue matches that are not connected, each with Connect.
 * - Connect (owner or admin only; anyone else reads who can) opens the sign-in in a window. When
 *   it worked the app joins the connected list ticked, and one line says it is connected for the
 *   whole workspace. A blocked window asks for pop-ups; the page never navigates away, so the
 *   unsaved form around the tab is kept.
 */
import { useCallback, useId, useRef, useState } from 'react'
import { Search } from 'lucide-react'

import type { TileSize } from '@/components/shared/page/columns'
import { ConnectControl } from '@/components/tools/connect-control'
import { useCanConnectApps } from '@/components/tools/use-tools-connect'
import { Input } from '@/components/ui/input'
import type { AppAccessMode } from '../page/draft/settings-draft-model'
import type { AgentAssignedTool, PickerApp } from './agent-tool'
import {
  EVERY_APP_HELP,
  EVERY_APP_LABEL,
  NARROW_ACCESS_WARNING,
  NO_APPS_CONNECTED,
  SEARCH_PLACEHOLDER,
  SELECTED_APPS_HELP,
  SELECTED_APPS_LABEL,
} from './picker-copy'
import { PickerAppLists } from './picker-app-lists'
import type { PickerFold } from './picker-app-lists'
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
  /** What the agent had at the last save, and whether the card with the other apps is open. */
  readonly fold: PickerFold
  /** The agent's assigned apps from its read; none for a new agent. */
  readonly agentTools?: readonly AgentAssignedTool[]
  /**
   * The agent page's Tools tab (PRD-291 §4.9a): the apps are tiles that fill the width at their smallest size, so
   * four or five sit across a wide tab. Otherwise the tiles are the medium size. Either way the count of columns
   * comes from the width the picker is given, never the window's.
   */
  readonly wide?: boolean
  /** A viewer's read: every tick box is disabled and nothing is hidden. */
  readonly readOnly?: boolean
  /** PRD-318 US-302.4 (D1): whether this agent inherits every connected app or only ticked ones. */
  readonly appAccessMode?: AppAccessMode
  /** The agent's saved access mode, used to warn when narrowing from 'all' to 'selected'. */
  readonly savedAppAccessMode?: AppAccessMode
  readonly onAppAccessModeChange?: (mode: AppAccessMode) => void
}

const NO_TOOLS: readonly AgentAssignedTool[] = []

/**
 * PRD-291 US-406: the magnifier sits over the search box's left padding. The box (`Input`) has `backdrop-blur`,
 * which makes it a stacking context painted above an earlier positioned sibling of z-index auto, so without a
 * z-index of its own the icon was painted under the box and showed only as a blurred square.
 */
export const SEARCH_ICON_CLASS = 'pointer-events-none absolute left-3 top-1/2 z-10 h-4 w-4 -translate-y-1/2 text-muted-foreground'

/** The size of an app's tile: the smallest on the agent page's wide Tools tab. */
export function pickerTileSize(wide: boolean): TileSize {
  return wide ? 'small' : 'medium'
}

export function toggledIds(ids: readonly number[], id: number): number[] {
  return ids.includes(id) ? ids.filter((value) => value !== id) : [...ids, id]
}

export function withId(ids: readonly number[], id: number): number[] {
  return ids.includes(id) ? [...ids] : [...ids, id]
}

const NONE_CONNECTED_HERE: readonly number[] = []

/**
 * Connect, wired to this tab: the id to tick is remembered per app when its connect starts. An app connected here
 * stays beside the agent's own, where the person can see it is ticked, not in the card with the other apps.
 */
function useTickingConnect(onChange: ToolIdsUpdate, appAccessMode?: AppAccessMode) {
  const startedIds = useRef(new Map<string, number>())
  const modeRef = useRef(appAccessMode)
  modeRef.current = appAccessMode
  const [connectedHere, setConnectedHere] = useState(NONE_CONNECTED_HERE)
  const onConnected = useCallback((app: string) => {
    const id = startedIds.current.get(app)
    if (id === undefined) return
    if (modeRef.current !== 'all') onChange((ids) => withId(ids, id))
    setConnectedHere((ids) => withId(ids, id))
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
  return { ...control, connect, connectedHere }
}

function LoadingRows() {
  return (
    <div className="grid grid-cols-2 gap-4" data-testid="picker-loading">
      <div className="h-10 bg-secondary/20 animate-pulse rounded" />
      <div className="h-10 bg-secondary/20 animate-pulse rounded" />
    </div>
  )
}

function AppAccessModeControl({
  baseId,
  mode,
  savedMode,
  disabled,
  onChange,
}: {
  readonly baseId: string
  readonly mode: AppAccessMode
  readonly savedMode?: AppAccessMode
  readonly disabled: boolean
  readonly onChange: (mode: AppAccessMode) => void
}) {
  const showWarning = savedMode === 'all' && mode === 'selected'
  return (
    <fieldset className="space-y-2 rounded-md border border-border/60 p-3" data-testid="app-access-mode">
      <legend className="px-1 text-xs font-medium text-muted-foreground">App access</legend>
      <label className="flex items-start gap-2 text-xs cursor-pointer" htmlFor={`${baseId}-mode-all`}>
        <input
          id={`${baseId}-mode-all`}
          type="radio"
          name={`${baseId}-app-access-mode`}
          checked={mode === 'all'}
          disabled={disabled}
          onChange={() => onChange('all')}
          className="mt-0.5"
        />
        <span>
          <span className="font-medium text-foreground block">{EVERY_APP_LABEL}</span>
          <span className="text-muted-foreground">{EVERY_APP_HELP}</span>
        </span>
      </label>
      <label className="flex items-start gap-2 text-xs cursor-pointer" htmlFor={`${baseId}-mode-selected`}>
        <input
          id={`${baseId}-mode-selected`}
          type="radio"
          name={`${baseId}-app-access-mode`}
          checked={mode === 'selected'}
          disabled={disabled}
          onChange={() => onChange('selected')}
          className="mt-0.5"
        />
        <span>
          <span className="font-medium text-foreground block">{SELECTED_APPS_LABEL}</span>
          <span className="text-muted-foreground">{SELECTED_APPS_HELP}</span>
        </span>
      </label>
      {showWarning && (
        <p role="alert" className="rounded bg-amber-500/10 px-2.5 py-1.5 text-xs text-amber-700 dark:text-amber-300" data-testid="narrow-access-warning">
          {NARROW_ACCESS_WARNING}
        </p>
      )}
    </fieldset>
  )
}

export function AgentToolsPicker({
  selectedIds,
  onChange,
  fold,
  agentTools = NO_TOOLS,
  wide = false,
  readOnly = false,
  appAccessMode,
  savedAppAccessMode,
  onAppAccessModeChange,
}: AgentToolsPickerProps) {
  const baseId = useId()
  const lists = usePickerLists(agentTools)
  const search = usePickerSearch(lists.listedNames)
  const permission = useCanConnectApps()
  const { connecting, connect, connectedHere, notice, clearNotice } = useTickingConnect(onChange, appAccessMode)
  const toggle = useCallback((app: PickerApp) => {
    clearNotice()
    if (appAccessMode === 'all' && onAppAccessModeChange) onAppAccessModeChange('selected')
    onChange((ids) => toggledIds(ids, app.id))
  }, [onChange, clearNotice, appAccessMode, onAppAccessModeChange])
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
  const drawRow = (app: PickerApp) => (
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
  )
  const showModeControl = Boolean(
    !lists.loading && onAppAccessModeChange && appAccessMode && (lists.connected.length > 0 || appAccessMode === 'selected'),
  )

  return (
    <div className="space-y-4" data-testid="agent-tools-picker">
      <div className="relative">
        <Search className={SEARCH_ICON_CLASS} aria-hidden="true" data-testid="picker-search-icon" />
        <Input
          value={search.search}
          onChange={(event) => typeSearch(event.target.value)}
          placeholder={SEARCH_PLACEHOLDER}
          aria-label={SEARCH_PLACEHOLDER}
          className="pl-9"
        />
      </div>
      <SearchResults search={search} connectFor={connectFor} tile={pickerTileSize(wide)} />
      <PickerNoticeLine notice={notice} />
      {showModeControl && appAccessMode && onAppAccessModeChange && (
        <AppAccessModeControl
          baseId={baseId}
          mode={appAccessMode}
          savedMode={savedAppAccessMode}
          disabled={readOnly}
          onChange={onAppAccessModeChange}
        />
      )}
      {lists.loading ? <LoadingRows /> : rows.length === 0 ? (
        <p className="text-sm text-muted-foreground py-4" data-testid="picker-empty">{NO_APPS_CONNECTED}</p>
      ) : (
        <PickerAppLists
          apps={rows} selectedIds={selectedIds} fold={fold} search={search.search} tile={pickerTileSize(wide)} drawRow={drawRow}
          appAccessMode={appAccessMode}
          connectedCount={lists.connected.length}
          isOwn={(app) => notConnected.has(app.name) || connectedHere.includes(app.id)}
        />
      )}
    </div>
  )
}
