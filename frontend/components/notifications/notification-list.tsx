'use client'

/**
 * The bell panel's list: the newest notifications, and Show more for the ones before them, down to the first
 * (PRD-315 3.4: the panel stopped at twenty). Each press adds one more part under the ones on screen. A part
 * that did not load says so and offers Try again (3.6): it read "You're all caught up".
 */
import { useState, type ReactNode } from 'react'
import { Bell } from 'lucide-react'

import { ErrorState } from '@/components/shared/error-state'
import { useNotifications, type NotificationRow } from '@/hooks/use-notifications-api'

export const NOTIFICATIONS_PER_PART = 20

interface NotificationListProps {
  renderRow: (row: NotificationRow) => ReactNode
}

interface NotificationPartProps extends NotificationListProps {
  /** How many newer notifications the parts above hold. */
  offset: number
  /** Asks for the next part; only the last part on screen has it. */
  onShowMore?: () => void
}

function NothingNew() {
  return (
    <div className="px-4 py-10 text-center">
      <Bell className="w-8 h-8 mx-auto text-muted-foreground/40 mb-2" />
      <p className="text-sm text-muted-foreground">No notifications</p>
      <p className="text-[11px] text-muted-foreground/70 mt-1">
        You&apos;re all caught up.
      </p>
    </div>
  )
}

function NotificationPart({ offset, onShowMore, renderRow }: NotificationPartProps) {
  const { data, isLoading, isError, refetch } = useNotifications({ limit: NOTIFICATIONS_PER_PART, offset })

  if (isLoading) {
    return <div className="px-4 py-10 text-center text-xs text-muted-foreground">Loading…</div>
  }
  if (isError && !data) {
    return (
      <ErrorState
        title="Notifications did not load"
        description="Nothing was changed. Try again in a moment."
        onRetry={() => void refetch()}
        className="py-8"
      />
    )
  }

  const rows = data?.notifications ?? []
  if (rows.length === 0) return offset === 0 ? <NothingNew /> : null

  const shown = offset + rows.length
  const total = data?.total ?? shown
  return (
    <>
      {rows.map(renderRow)}
      {onShowMore && shown < total && (
        <button
          type="button"
          onClick={onShowMore}
          className="flex min-h-[44px] w-full items-center justify-center gap-2 px-4 text-xs font-medium text-foreground transition-colors hover:bg-muted/30"
        >
          Show more
          <span className="font-normal text-muted-foreground">{`${shown} of ${total} shown`}</span>
        </button>
      )}
    </>
  )
}

export function NotificationList({ renderRow }: NotificationListProps) {
  const [parts, setParts] = useState(1)
  return (
    <>
      {Array.from({ length: parts }, (_, part) => (
        <NotificationPart
          key={part}
          offset={part * NOTIFICATIONS_PER_PART}
          onShowMore={part === parts - 1 ? () => setParts(parts + 1) : undefined}
          renderRow={renderRow}
        />
      ))}
    </>
  )
}
