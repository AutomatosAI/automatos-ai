import { describe, it, expect } from 'vitest'

import { NOTIFICATION_SETTINGS_HREF, linkFor } from '@/components/notifications/notification-bell'
import { sectionFromPath } from '@/lib/command-center/sections'
import type { NotificationRow } from '@/hooks/use-notifications-api'

// PRD-227 US-003 — bell deep-link drift guard.
//
// Every `link_type` the backend writes to a NOTIFICATION ROW must resolve to a
// route in linkFor(), so a future producer added without a bell case fails CI
// here instead of silently marking-read and navigating nowhere (PRD G4: every
// notification is navigable).
//
// FIXTURE = the link_types passed to NotificationDispatcher.dispatch(...) — the
// only writer of notification rows the bell renders. Regenerate from the
// orchestrator repo root with:
//
//   grep -rhoE 'link_type=[\"'"'"'][a-z_]+[\"'"'"']' orchestrator --include='*.py' \
//     | sort -u   # then keep only the NotificationDispatcher.dispatch call sites
//
// Verified 2026-08-27. Note the reconciliation vs the PRD's provisional list:
//   • 'scheduled_task' is written ONLY to chat-message sources
//     (deliver_background_message), never a notification row, and no frontend
//     navigates message.source.link_type — so it is out of the bell's scope.
//   • 'trigger' / 'agent' have NO backend producer (linkFor keeps defensive
//     cases, but they are deliberately NOT in this fixture so removing those
//     dead cases later is not blocked by this guard).
const BACKEND_NOTIFICATION_LINK_TYPES = [
  'task', // api/board_tasks.py, services/board_dispatcher.py
  'mission', // services/coordinator_service.py (_dispatch_mission_event)
  'playbook', // api/recipe_executor.py, services/playbook_scheduler.py
  'heartbeat', // services/heartbeat_service.py
  'report', // services/report_service.py
  'approval_grant', // modules/tools/execution/tool_grants.py, services/board_approval.py, services/watch_rerun.py
  'watch', // services/watch_notifications.py
  'question', // PRD-225: modules/tools/discovery/handlers_asks.py (question_pending)
  'social_post', // PRD-251 US-206: modules/socials/notify.py (approval_pending)
  'social_plan', // PRD-251B US-B205: modules/socials/plan_notify.py (a plan's notices)
  'social_batch', // PRD-251C US-C204: plan_notify.notify_review (a batch to review)
  'social_posted', // PRD-251C US-C403: plan_notify.notify_weekly_note (the weekly note)
  'content_report', // PRD-266 US-016a: services/content_reports/service.py (the owner's notice)
  'chat', // PRD-266 US-012b: services/notification_events/auto_message.py (Auto messaged you)
  'room', // Issue #1806: services/notification_events/room_mention.py (room @mention)
  'suggestion', // PRD-268 US-C08a: services/proactive/delivery.py (suggestion_ready)
  'app_connection', // PRD-286 US-505: core/composio/expiry_notice.py (a sign-in expired; link_id = the app, lower case)
  'model_key', // PRD-287 US-406: core/llm/model_notice.py (a key in use stopped working; link_id = the provider)
  'model', // PRD-287 US-406: core/llm/model_notice.py (a model agents are on was retired; link_id = the provider)
  'server_key', // PRD-299 Wave 3: modules/tools/discovery/notify_key_writes.py (a server key's message; link_id = the key)
  'spending_limit', // PRD-307: services/budgets/notices.py (the workspace's spending limit is close, or reached; link_id = day or month)
  'dashboard', // PRD-308 Wave 4: services/dashboards/telemetry/alert_handoff.py (dashboard threshold alert; link_id = dashboard id)
  'workflow_run', // PRD-320: services/workflow_engine/tell.py (a step waits for you, or a run ended; link_id = the run)
  'workflow', // PRD-320 US-307: services/workflow_engine/confirm.py (a version waits for a yes; link_id = the workflow)
] as const

function row(link_type: string | null, link_id: string | null = null): NotificationRow {
  return {
    id: 'n1',
    workspace_id: 'ws1',
    user_id: 1,
    event_type: 'x',
    title: 't',
    message: null,
    link_type,
    link_id,
    agent_id: null,
    agent_name: null,
    status: 'ok',
    read_at: null,
    dismissed_at: null,
    created_at: '2026-08-27T00:00:00Z',
  }
}

describe('PRD-227 US-003 — bell deep-link drift guard', () => {
  it('routes every backend notification link_type to a non-null destination', () => {
    for (const lt of BACKEND_NOTIFICATION_LINK_TYPES) {
      const route = linkFor(row(lt))
      expect(route, `link_type '${lt}' has no linkFor route — add a case`).not.toBeNull()
      expect(typeof route).toBe('string')
      expect(route!.length).toBeGreaterThan(0)
    }
  })

  it('routes approval_grant → Governance and watch → Watchlist (the new cases)', () => {
    expect(linkFor(row('approval_grant'))).toBe('/command-center/governance')
    expect(linkFor(row('watch'))).toBe('/command-center/watchlist')
  })

  it('routes a plan notice to its page, a batch to the Queue and the weekly note to the plan\'s Posted (PRD-251B/C)', () => {
    expect(linkFor(row('social_plan', 'p1'))).toBe('/deliverables?tab=socials&view=plans&plan=p1')
    expect(linkFor(row('social_batch', 'p1'))).toBe('/deliverables?tab=socials&view=queue')
    expect(linkFor(row('social_posted', 'p1'))).toBe('/deliverables?tab=socials&view=posted&plan=p1')
  })

  it('PRD-266 US-012b: Auto messaged you opens that chat, or the chat page without one', () => {
    expect(linkFor(row('chat', '0d9f2c51-7a43-4b8e-9c61-2e5f7a1b3c4d'))).toBe(
      '/chat?chatId=0d9f2c51-7a43-4b8e-9c61-2e5f7a1b3c4d',
    )
    expect(linkFor(row('chat'))).toBe('/chat')
  })

  it('Issue #1806: a room mention opens that room via /rooms?room=<id>, or /rooms without one', () => {
    expect(linkFor(row('room', '0d9f2c51-7a43-4b8e-9c61-2e5f7a1b3c4d'))).toBe(
      '/rooms?room=0d9f2c51-7a43-4b8e-9c61-2e5f7a1b3c4d',
    )
    expect(linkFor(row('room'))).toBe('/rooms')
  })

  it('PRD-286 US-505: an expired sign-in opens that app on Tools & Integrations', () => {
    expect(linkFor(row('app_connection', 'gmail'))).toBe('/tools?app=gmail')
    expect(linkFor(row('app_connection', 'GOOGLE_DRIVE'))).toBe('/tools?app=google_drive')
    expect(linkFor(row('app_connection'))).toBe('/tools')
  })

  it('PRD-287 US-406: a key that stopped working or a retired model opens Settings → Models', () => {
    expect(linkFor(row('model_key', 'openai'))).toBe('/settings/models')
    expect(linkFor(row('model', 'anthropic'))).toBe('/settings/models')
    expect(linkFor(row('model_key'))).toBe('/settings/models')
  })

  it("PRD-299 Wave 3: a server key's message opens Settings → API keys, where the key is kept", () => {
    expect(linkFor(row('server_key', 'sdk:0d9f2c51-7a43-4b8e-9c61-2e5f7a1b3c4d'))).toBe('/settings/api-keys')
    expect(linkFor(row('server_key'))).toBe('/settings/api-keys')
  })

  it('PRD-307: a spending limit that is close or reached opens Settings → Limits', () => {
    expect(linkFor(row('spending_limit', 'day'))).toBe('/settings/limits')
    expect(linkFor(row('spending_limit'))).toBe('/settings/limits')
  })

  it("PRD-293 §4.3: the footer's notification settings open Settings → Notifications at its own address", () => {
    expect(NOTIFICATION_SETTINGS_HREF).toBe('/settings/notifications')
  })

  it('PRD-291 US-111: an agent notice opens the agent page, or the roster without an id', () => {
    expect(linkFor(row('agent', '12'))).toBe('/agents/12')
    expect(linkFor(row('agent'))).toBe('/agents')
  })

  it('routes question → the Questions tab (PRD-225)', () => {
    expect(linkFor(row('question'))).toBe('/command-center/questions')
  })

  it('PRD-252 R1: a notice that names its ticket or question opens it on the board', () => {
    expect(linkFor(row('task', '1169'))).toBe('/command-center/board?task_id=1169')
    // A question notice carries only the question; the board finds its ticket.
    expect(linkFor(row('question', '41'))).toBe('/command-center/board?question=41')
    expect(linkFor(row('task'))).toBe('/command-center/board')
  })

  it('PRD-292 D1: what opened the old Feed tab opens the Activity section, a report with its id', () => {
    expect(linkFor(row('heartbeat'))).toBe('/command-center/activity')
    expect(linkFor(row('trigger'))).toBe('/command-center/activity')
    expect(linkFor(row('report', '12'))).toBe('/command-center/activity?report=12')
    expect(linkFor(row('report'))).toBe('/command-center/activity')
  })

  it('the Command Center routes name sections the page actually draws', () => {
    // Cross-file guard: a section rename must break this, not just dead-link
    // the bell. Each route's path must name a section, never fall back to
    // Summary for an address the page does not know.
    for (const lt of ['approval_grant', 'watch', 'question', 'heartbeat', 'report'] as const) {
      const route = linkFor(row(lt, lt === 'report' ? '12' : null))!
      const where = sectionFromPath(route)
      expect(where.replace, route).toBe(false)
      expect(where.section, route).not.toBe('summary')
    }
  })

  // --- self-check: prove the guard can actually fail -----------------------

  it('returns null for an unhandled link_type (so the guard above is not vacuous)', () => {
    // If any fixture literal lost its case it would fall to this default and
    // return null, failing the first test. This proves that path is live.
    expect(linkFor(row('definitely_not_a_link_type'))).toBeNull()
  })

  it('returns null when link_type is absent', () => {
    expect(linkFor(row(null))).toBeNull()
  })
})
