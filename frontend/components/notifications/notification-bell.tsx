'use client'

/**
 * NotificationBell (PRD-128 US-008)
 * -----------------------------------
 * Bell icon + popover dropdown wired to /api/notifications.
 * - Polls unread-count every 30s
 * - Lists them when the popover opens, newest first, with Show more (notification-list.tsx)
 * - Clicking a row marks it read and navigates via next/navigation router.push
 * - Dismiss (x), Mark-all-read, and a footer link to /settings/notifications
 */

import { useState } from 'react'
import { useRouter } from 'next/navigation'
import { agentHref } from '@/lib/agents/agent-address'
import { WORKFLOWS_HREF, workflowHref, workflowRunHref } from '@/lib/workflow-links'
import { Bell, Check, Hash, X, Settings as SettingsIcon } from 'lucide-react'
import { formatDistanceToNow } from 'date-fns'

import { Button } from '@/components/ui/button'
import {
  Popover,
  PopoverTrigger,
  PopoverContent,
} from '@/components/ui/popover'
import {
  NotificationRow,
  useUnreadNotificationCount,
  useMarkNotificationRead,
  useMarkAllNotificationsRead,
  useDismissNotification,
} from '@/hooks/use-notifications-api'
import { BOARD_HREF, QUESTIONS_HREF, SUGGESTED_HREF, questionIdHref, suggestionHref, ticketHref } from '@/lib/ticket-links'
import { commandCenterHref } from '@/lib/command-center/sections'
import { TOOLS_PATH, toolsAppPath } from '@/lib/tools/links'
import { SETTINGS_MODELS_PATH } from '@/lib/settings/models-links'
import { settingsSectionHref } from '@/lib/settings/sections'
import { roomHref } from '@/lib/rooms/links'
import { NotificationList } from './notification-list'

// PRD-293 §4.3: the person's own notification settings, Settings → Notifications.
export const NOTIFICATION_SETTINGS_HREF = settingsSectionHref('notifications')

// ---------------------------------------------------------------------------
// Route mapping
// ---------------------------------------------------------------------------

/**
 * Derive the in-app route for a notification based on its ``link_type`` /
 * ``link_id``. Returns ``null`` when there is no meaningful destination, in
 * which case the row still marks itself read but does not navigate.
 *
 * Exported for the PRD-227 US-003 drift guard: a unit test enumerates every
 * ``link_type`` the backend writes to a notification row and asserts each
 * resolves here, so a future producer without a case fails CI instead of
 * navigating nowhere. Every Command Center link is a section's own address
 * (lib/command-center/sections.ts, PRD-292 §4.1).
 */
function secondaryLinkFor(linkType: string, linkId: string | null): string | null {
  switch (linkType) {
    // PRD-251 US-206: a social post waiting for approval → that post in the Socials tab.
    case 'social_post':
      return linkId ? `/deliverables?tab=socials&post=${linkId}` : '/deliverables?tab=socials'
    // PRD-251B/C: a plan's notice → its page; a batch to review → the Queue; the weekly note → the plan's Posted.
    case 'social_plan':
      return linkId ? `/deliverables?tab=socials&view=plans&plan=${linkId}` : '/deliverables?tab=socials&view=plans'
    case 'social_batch':
      return '/deliverables?tab=socials&view=queue'
    case 'social_posted':
      return linkId ? `/deliverables?tab=socials&view=posted&plan=${linkId}` : '/deliverables?tab=socials&view=posted'
    // PRD-268 US-W01a: a suggestion_ready row → its card in the Command Center's Suggested list.
    case 'suggestion':
      return linkId ? suggestionHref(linkId) : SUGGESTED_HREF
    // PRD-286 US-505: an app's sign-in expired → its popup on Tools & Integrations, with Reconnect.
    case 'app_connection':
      return linkId ? toolsAppPath(linkId) : TOOLS_PATH
    // PRD-287 US-406: a key in use stopped working, or a model agents are on was retired → Settings → Models.
    case 'model_key':
    case 'model':
      return SETTINGS_MODELS_PATH
    // PRD-299 Wave 3: a server key's message to the owner → Settings → API keys, where the key is kept.
    case 'server_key':
      return settingsSectionHref('api-keys')
    // PRD-307: the workspace's spending limit is close, or reached → Settings → Limits.
    case 'spending_limit':
      return settingsSectionHref('limits')
    // PRD-320: a workflow's step waits for you, or a run ended → that run.
    case 'workflow_run':
      return linkId ? workflowRunHref(linkId) : WORKFLOWS_HREF
    // PRD-320: a version of a workflow waits for a second person's yes → that workflow.
    case 'workflow':
      return linkId ? workflowHref(linkId) : WORKFLOWS_HREF
    // PRD-308 Wave 4: a dashboard threshold alert → that dashboard.
    case 'dashboard':
      return linkId ? `/dashboards/${encodeURIComponent(linkId)}` : '/dashboards'
    default:
      return null
  }
}

export function linkFor(row: NotificationRow): string | null {
  const { link_type, link_id } = row
  if (!link_type) return null

  switch (link_type) {
    // PRD-252 R1: a ticket's notice opens that ticket.
    case 'task':
      return link_id ? ticketHref(link_id) : BOARD_HREF
    case 'mission':
      return link_id ? `/assignments?tab=missions&mission=${link_id}` : '/assignments?tab=missions'
    case 'playbook':
      return link_id ? `/assignments?tab=playbooks&execution=${link_id}` : '/assignments?tab=playbooks'
    // PRD-292 D1: what opened Classic's Feed opens the Activity section, in both styles.
    case 'heartbeat':
    case 'trigger':
      return commandCenterHref('activity')
    case 'report':
      return commandCenterHref('activity', link_id ? { report: link_id } : {})
    case 'agent':
      return link_id ? agentHref(link_id) : '/agents'
    // PRD-227 US-003: approval grants → the Command Center Governance pane
    // (its ws-admin-gated approvals surface); watches → the Watchlist tab.
    case 'approval_grant':
      return commandCenterHref('governance')
    case 'watch':
      return commandCenterHref('watchlist')
    // PRD-266 US-016c: a content report → Governance, whose Audit pane lists it
    // (owners and admins: who receives the notice and who can open the tab).
    case 'content_report':
      return commandCenterHref('governance')
    // PRD-266 US-012b: Auto messaged you → that chat (the Command Center feed's chat link).
    case 'chat':
      return link_id ? `/chat?chatId=${link_id}` : '/chat'
    // Issue #1806: a room @mention → that room on /rooms?room=<id>.
    case 'room':
      return roomHref(link_id)
    // PRD-225: an agent question → answering resumes the work. PRD-252 R1: the
    // board opens the ticket it was asked on, at the question.
    case 'question':
      return link_id ? questionIdHref(link_id) : QUESTIONS_HREF
    default:
      return secondaryLinkFor(link_type, link_id)
  }
}

// ---------------------------------------------------------------------------
// Status icon
// ---------------------------------------------------------------------------

function statusDotClass(status: string): string {
  switch (status) {
    case 'error':
      return 'bg-destructive'
    case 'warning':
      return 'bg-warning'
    case 'ok':
    default:
      return 'bg-primary'
  }
}

// ---------------------------------------------------------------------------
// Row
// ---------------------------------------------------------------------------

interface NotificationItemProps {
  row: NotificationRow
  onClick: (row: NotificationRow) => void
  onDismiss: (row: NotificationRow) => void
}

function NotificationItem({ row, onClick, onDismiss }: NotificationItemProps) {
  const unread = !row.read_at
  const isRoomMention = row.link_type === 'room'
  const relative = row.created_at
    ? formatDistanceToNow(new Date(row.created_at), { addSuffix: true })
    : ''

  return (
    <div
      className={`group relative flex items-start gap-2 px-4 py-3 border-b border-border/30 transition-colors hover:bg-primary/5 ${
        unread ? 'bg-primary/[0.03]' : ''
      }`}
    >
      <button
        type="button"
        onClick={() => onClick(row)}
        className="flex flex-1 min-w-0 items-start gap-3 text-left rounded-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary focus-visible:ring-offset-1 focus-visible:ring-offset-background"
      >
        {isRoomMention ? (
          <Hash
            className={`mt-1 h-3.5 w-3.5 flex-shrink-0 text-primary ${unread ? '' : 'opacity-40'}`}
            aria-hidden
          />
        ) : (
          <span
            className={`mt-1.5 h-2 w-2 flex-shrink-0 rounded-full ${statusDotClass(row.status)} ${
              unread ? '' : 'opacity-40'
            }`}
            aria-hidden
          />
        )}
        <div className="flex-1 min-w-0">
          <div className="flex items-start justify-between gap-2">
            <p className="text-sm font-medium text-foreground truncate">
              {row.title}
            </p>
            <span className="text-[11px] text-muted-foreground whitespace-nowrap shrink-0">
              {relative}
            </span>
          </div>
          {row.message && (
            <p className="text-xs text-muted-foreground line-clamp-2 mt-0.5">
              {row.message}
            </p>
          )}
          {row.agent_name && (
            <p className="text-[11px] text-primary/80 mt-1">
              {row.agent_name}
            </p>
          )}
        </div>
      </button>
      <button
        type="button"
        aria-label="Dismiss notification"
        onClick={() => onDismiss(row)}
        className="h-8 w-8 flex-shrink-0 rounded-lg border border-border/50 bg-background/80 text-muted-foreground opacity-70 transition-all hover:opacity-100 hover:bg-muted hover:text-foreground group-hover:opacity-100 focus-visible:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary focus-visible:ring-offset-1 focus-visible:ring-offset-background flex items-center justify-center"
      >
        <X className="w-3.5 h-3.5" />
      </button>
    </div>
  )
}

// ---------------------------------------------------------------------------
// Bell
// ---------------------------------------------------------------------------

export function NotificationBell() {
  const router = useRouter()
  const [open, setOpen] = useState(false)

  const { data: unreadData } = useUnreadNotificationCount()
  const unreadCount = unreadData?.count ?? 0

  const markRead = useMarkNotificationRead()
  const markAllRead = useMarkAllNotificationsRead()
  const dismiss = useDismissNotification()

  const handleClick = (row: NotificationRow) => {
    if (!row.read_at) {
      markRead.mutate(row.id)
    }
    const route = linkFor(row)
    if (route) {
      setOpen(false)
      router.push(route)
    }
  }

  const handleDismiss = (row: NotificationRow) => {
    dismiss.mutate(row.id)
  }

  const handleMarkAll = () => {
    markAllRead.mutate()
  }

  const handleOpenSettings = () => {
    setOpen(false)
    router.push(NOTIFICATION_SETTINGS_HREF)
  }

  const badgeLabel = unreadCount > 9 ? '9+' : String(unreadCount)

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <Button
          variant="ghost"
          size="icon"
          aria-label={`Notifications${unreadCount > 0 ? ` (${unreadCount} unread)` : ''}`}
          className="relative text-primary hover:text-primary/80 hover:bg-primary/5"
        >
          <Bell className="w-5 h-5" />
          {unreadCount > 0 && (
            <span className="absolute -top-1 -right-1 min-w-[18px] h-[18px] px-1 bg-primary rounded-full text-[10px] font-semibold flex items-center justify-center text-primary-foreground">
              {badgeLabel}
            </span>
          )}
        </Button>
      </PopoverTrigger>
      <PopoverContent
        align="end"
        sideOffset={8}
        collisionPadding={8}
        className="w-96 max-w-[calc(100vw-1rem)] p-0 overflow-hidden"
      >
        <div className="flex items-center justify-between px-4 py-3 border-b border-border/40">
          <div className="flex items-center gap-2">
            <Bell className="w-4 h-4 text-primary" />
            <h3 className="text-sm font-semibold">Notifications</h3>
            {unreadCount > 0 && (
              <span className="text-[11px] text-muted-foreground">
                {unreadCount} unread
              </span>
            )}
          </div>
          {unreadCount > 0 && (
            <button
              type="button"
              onClick={handleMarkAll}
              disabled={markAllRead.isLoading}
              className="inline-flex items-center gap-1 text-[11px] text-primary hover:text-primary/80 disabled:opacity-50"
            >
              <Check className="w-3 h-3" />
              Mark all read
            </button>
          )}
        </div>

        <div className="max-h-96 overflow-y-auto">
          <NotificationList
            renderRow={(row) => (
              <NotificationItem
                key={row.id}
                row={row}
                onClick={handleClick}
                onDismiss={handleDismiss}
              />
            )}
          />
        </div>

        <button
          type="button"
          onClick={handleOpenSettings}
          className="w-full flex items-center justify-center gap-2 px-4 py-2.5 border-t border-border/40 text-xs text-muted-foreground hover:text-foreground hover:bg-muted/30 transition-colors"
        >
          <SettingsIcon className="w-3 h-3" />
          Notification settings
        </button>
      </PopoverContent>
    </Popover>
  )
}
