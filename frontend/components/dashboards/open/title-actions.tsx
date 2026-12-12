'use client'

/**
 * PRD-300, the page at rest (owner's decision of 12 Dec 2026) — what sits beside an open dashboard's title: for a
 * manager, Edit (a pencil and "Edit"), which reads Done while the dashboard is edited; then the "⋯" menu
 * (./dashboard-menu.tsx) for anyone. Done with something unsaved asks first (the editor's own question).
 */
import { Check, Pencil } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { DONE, EDIT } from '@/lib/dashboards/labels-at-rest'

import { DropChangeDialog } from '../edit/drop-change-dialog'
import { BAR_BUTTON, BAR_ICON } from './bar-button'
import { DashboardMenu, type DashboardMenuProps } from './dashboard-menu'
import type { EditMode } from './use-edit-mode'

function EditButton({ edit }: { edit: EditMode }) {
  if (edit.on) {
    return (
      <Button type="button" size="sm" className={BAR_BUTTON} onClick={edit.done}>
        <Check aria-hidden className={BAR_ICON} />
        {DONE}
      </Button>
    )
  }
  return (
    <Button type="button" size="sm" variant="outline" className={BAR_BUTTON} onClick={edit.start}>
      <Pencil aria-hidden className={BAR_ICON} />
      {EDIT}
    </Button>
  )
}

export interface TitleActionsProps extends DashboardMenuProps {
  /** A manager's editing; null for anyone else, who gets the menu alone. */
  readonly edit: EditMode | null
}

export function TitleActions({ edit, ...menu }: TitleActionsProps) {
  return (
    <div className="flex items-center gap-2" data-testid="title-actions">
      {edit !== null && <EditButton edit={edit} />}
      <DashboardMenu {...menu} />
      {edit !== null && <DropChangeDialog open={edit.asking} onOpenChange={edit.setAsking} onDrop={edit.leave} />}
    </div>
  )
}
