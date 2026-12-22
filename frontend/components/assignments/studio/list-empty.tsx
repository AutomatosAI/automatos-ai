'use client'

import type { LucideIcon } from 'lucide-react'

import { EmptyState } from '@/components/shared/empty-state'
import { Button } from '@/components/ui/button'

/** Under the title of a Missions or Playbooks list whose read failed: nothing is lost, and Try again asks again. */
export const LIST_DID_NOT_LOAD = 'Nothing was changed. Check your connection, then try again.'

interface ListEmptyProps {
  icon: LucideIcon
  title: string
  description: string
  actionLabel: string
  /** With none, the card has no button. */
  onAction?: () => void
}

/** What the Missions or Playbooks list shows when the workspace has none: one card, with the button that fills it (PRD-315 3.7). */
export function ListEmpty({ icon, title, description, actionLabel, onAction }: ListEmptyProps) {
  return (
    <div className="pg-panel">
      <EmptyState
        icon={icon}
        title={title}
        description={description}
        action={onAction ? <Button size="sm" onClick={onAction}>{actionLabel}</Button> : undefined}
      />
    </div>
  )
}
