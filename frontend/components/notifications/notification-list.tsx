'use client'

/**
 * The bell panel's list: the newest notifications, and Show more for the ones before them, down to the first
 * (PRD-315 3.4: the panel stopped at twenty). Each press adds one more part under the ones on screen. A list
 * that did not load says so and offers Try again (3.6): it read "You're all caught up".
 */
import type { ReactNode } from 'react'
import { Bell } from 'lucide-react'

import { ErrorState } from '@/components/shared/error-state'
import { useNotificationPages, type NotificationRow } from '@/hooks/use-notifications-api'

export const NOTIFICATIONS_PER_PART = 20

interface NotificationListProps {
  renderRow: (row: NotificationRow) => ReactNode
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

interface MoreProps {
  readonly shown: number
  readonly total: number
  readonly loading: boolean
  readonly onClick: () => void
}

function ShowMore({ shown, total, loading, onClick }: MoreProps) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={loading}
      className="flex min-h-[44px] w-full items-center justify-center gap-2 px-4 text-xs font-medium text-foreground transition-colors hover:bg-muted/30"
    >
      {loading ? 'Loading…' : 'Show more'}
      <span className="font-normal text-muted-foreground">{`${shown} of ${total} shown`}</span>
    </button>
  )
}

function DidNotLoad({ onRetry }: { readonly onRetry: () => void }) {
  return (
    <ErrorState
      title="Notifications did not load"
      description="Nothing was changed. Try again in a moment."
      onRetry={onRetry}
      className="py-8"
    />
  )
}

export function NotificationList({ renderRow }: NotificationListProps) {
  const list = useNotificationPages(NOTIFICATIONS_PER_PART)
  if (list.loading) return <div className="px-4 py-10 text-center text-xs text-muted-foreground">Loading…</div>
  if (list.failed) return <DidNotLoad onRetry={list.retry} />
  if (list.rows.length === 0) return <NothingNew />
  return (
    <>
      {list.rows.map(renderRow)}
      {list.moreFailed && <DidNotLoad onRetry={list.retry} />}
      {list.hasMore && !list.moreFailed && (
        <ShowMore shown={list.rows.length} total={list.total ?? list.rows.length} loading={list.loadingMore} onClick={list.showMore} />
      )}
    </>
  )
}
