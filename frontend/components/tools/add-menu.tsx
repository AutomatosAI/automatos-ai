'use client'

/**
 * PRD-315 4.4 — the one Add button in the head of Tools & Integrations: a short menu of what this person may add
 * here. Each item opens the form that exists for it, or goes to the list it is chosen from. With nothing to add
 * there is no button.
 *
 * The item runs once the menu has closed: a menu puts the cursor back on its button as it closes, which would take
 * it out of the form the item opened.
 */
import { useRef } from 'react'
import { ChevronDown, Plus } from 'lucide-react'

import { TOUCH_TARGET } from '@/components/shared/fold/chips'
import { Button } from '@/components/ui/button'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { cn } from '@/lib/utils'
import {
  ADD, ADD_CONNECTION, ADD_CONNECTION_LINE, ADD_CONNECTOR, ADD_CONNECTOR_LINE, ADD_DATASOURCE, ADD_DATASOURCE_LINE,
  ADD_SERVER, ADD_SERVER_LINE, CONNECT_AN_APP, CONNECT_AN_APP_LINE,
} from './developer-copy'
import type { DeveloperBlocksState } from './use-developer-blocks'

export interface AddItem {
  readonly label: string
  /** What it is, in a few words. */
  readonly line: string
  readonly run: () => void
}

export interface AddItemsInput {
  /** The person may connect apps, and All apps is on the page. */
  readonly canConnect: boolean
  /** An owner or admin. */
  readonly canManage: boolean
  readonly developer: DeveloperBlocksState
  readonly onConnectApp: () => void
}

/**
 * What this person may add on this install. The routes of connectors and MCP servers answer only who may add one, so
 * their items follow their blocks; every member reads the telemetry datasources, so that item asks for the role too.
 */
export function addItemsOf({ canConnect, canManage, developer, onConnectApp }: AddItemsInput): readonly AddItem[] {
  const { connectors, servers, datasources, add } = developer
  const hasConnectors = connectors.available === true && !connectors.loadError
  const offered: readonly (AddItem | false)[] = [
    canConnect && { label: CONNECT_AN_APP, line: CONNECT_AN_APP_LINE, run: onConnectApp },
    hasConnectors && { label: ADD_CONNECTOR, line: ADD_CONNECTOR_LINE, run: add.connector },
    hasConnectors && { label: ADD_CONNECTION, line: ADD_CONNECTION_LINE, run: add.connection },
    servers.available === true && !servers.loadError && { label: ADD_SERVER, line: ADD_SERVER_LINE, run: add.server },
    canManage && datasources.available === true && !datasources.loadError && { label: ADD_DATASOURCE, line: ADD_DATASOURCE_LINE, run: add.datasource },
  ]
  return offered.filter((item): item is AddItem => item !== false)
}

export function AddMenu({ items }: { readonly items: readonly AddItem[] }) {
  const chosen = useRef<AddItem | null>(null)
  if (items.length === 0) return null

  const runChosen = (event: Event) => {
    const item = chosen.current
    chosen.current = null
    if (!item) return
    event.preventDefault()
    item.run()
  }

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button type="button" size="sm" className={cn('gap-1.5', TOUCH_TARGET)} data-testid="tools-add">
          <Plus className="h-4 w-4" aria-hidden="true" />
          {ADD}
          <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-72 max-w-[calc(100vw-2rem)]" onCloseAutoFocus={runChosen}>
        {items.map((item) => (
          <DropdownMenuItem
            key={item.label}
            onSelect={() => { chosen.current = item }}
            className={cn('flex-col items-start gap-0.5 py-2', TOUCH_TARGET)}
          >
            <span className="font-medium">{item.label}</span>
            <span className="text-xs opacity-80">{item.line}</span>
          </DropdownMenuItem>
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
