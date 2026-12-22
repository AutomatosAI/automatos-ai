'use client'

/**
 * PRD-300 (owner's decision of 13 Dec 2026) — "Add to a dashboard" on a tile in the chat: the app's own dropdown, with
 * every dashboard that has a version shown (a manager may change each one; one whose first version still waits has no
 * document to add to), then "New dashboard". Choosing one holds the change and opens it (./use-add-card.ts); when a
 * draft is waiting elsewhere the person is asked first. A refusal is said under the button.
 */
import { LayoutDashboard, Plus } from 'lucide-react'

import { Button } from '@/components/ui/button'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { useDashboards } from '@/hooks/use-dashboards'
import { NEW_DASHBOARD } from '@/lib/dashboards/labels-at-rest'
import { ADD_TO_A_DASHBOARD, DASHBOARDS_NOT_READ, LOADING_YOUR_DASHBOARDS } from '@/lib/dashboards/labels-chat-card'
import type { DashboardListItem } from '@/lib/dashboards/types'
import type { TurnDashboardCard } from '@/types'

import { BAR_BUTTON, BAR_ICON } from '../open/bar-button'
import { ReplaceHeldDialog } from './replace-held-dialog'
import { useAddCard, type AddCard } from './use-add-card'

const ITEM = 'gap-2 text-[13px]'
const NOTE = 'px-2 py-1.5 text-[12.5px] text-muted-foreground'

export interface AddToDashboardProps {
  readonly card: TurnDashboardCard
  readonly chatId: string
}

/** The dashboards a tile can be added to: those with a version shown. */
export function dashboardsToOffer(list: readonly DashboardListItem[] | undefined): readonly DashboardListItem[] {
  return (list ?? []).filter((dashboard) => dashboard.shown)
}

function DashboardItems({ add }: { add: AddCard }) {
  const list = useDashboards()
  if (list.isLoading) return <p className={NOTE}>{LOADING_YOUR_DASHBOARDS}</p>
  if (list.isError) return <p className={NOTE}>{DASHBOARDS_NOT_READ}</p>
  const offered = dashboardsToOffer(list.data)
  if (offered.length === 0) return null
  return (
    <>
      {offered.map((dashboard) => (
        <DropdownMenuItem key={dashboard.id} className={ITEM} onSelect={() => add.choose({ kind: 'existing', dashboard })}>
          <LayoutDashboard aria-hidden className={BAR_ICON} />
          <span className="truncate">{dashboard.title}</span>
        </DropdownMenuItem>
      ))}
      <DropdownMenuSeparator />
    </>
  )
}

export function AddToDashboard({ card, chatId }: AddToDashboardProps) {
  const add = useAddCard(card, chatId)
  return (
    <div className="flex flex-col items-end gap-1" data-testid="add-to-dashboard">
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} disabled={add.busy}>
            <Plus aria-hidden className={BAR_ICON} />
            {ADD_TO_A_DASHBOARD}
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" className="w-[240px]">
          <DashboardItems add={add} />
          <DropdownMenuItem className={ITEM} onSelect={() => add.choose({ kind: 'new' })}>
            <Plus aria-hidden className={BAR_ICON} />
            {NEW_DASHBOARD}
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      {add.refused !== null && (
        <p role="alert" className="text-[12.5px] text-destructive">
          {add.refused}
        </p>
      )}
      <ReplaceHeldDialog open={add.asking !== null} onKeep={add.cancel} onReplace={add.confirm} />
    </div>
  )
}
