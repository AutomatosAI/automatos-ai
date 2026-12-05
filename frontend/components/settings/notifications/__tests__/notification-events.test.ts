/**
 * PRD-293 US-113 — the data layer of Settings → Notifications (`notification-events.ts`).
 *
 * - The events read is checked at the boundary: a wrong shape (a missing or unknown scope, no `can_change_workspace`)
 *   fails with a sentence.
 * - An event with no stored row is not set: it goes to the bell, drawn as In-app and on.
 * - A chosen outside destination with no connected channel is not delivering; a connected one, or one switched off,
 *   is not flagged. A push row (the phone's switch) is never read as a delivery.
 * - A change is the PUT for that one event: its push rows go back as they are, beside the one row chosen.
 */
import { describe, expect, it } from 'vitest'
import type { PreferenceRow } from '@/hooks/use-notifications-api'
import { notificationEventsOf, rowStateOf, rowsForChange, type NotificationDestination } from '../notification-events'

const DESTINATIONS: NotificationDestination[] = [
  { value: 'in_app', label: 'In-app', outside: false, connected: true },
  { value: 'telegram', label: 'Telegram', outside: true, connected: false },
  { value: 'slack', label: 'Slack', outside: true, connected: true },
  { value: 'webhook', label: 'Webhook', outside: true, connected: false },
  { value: 'silent', label: 'Silent', outside: false, connected: true },
]

function row(event_type: string, destination: string, enabled = true): PreferenceRow {
  return { event_type, destination, enabled, channel_connection_id: null }
}

describe('notificationEventsOf', () => {
  const heartbeat = { event_type: 'heartbeat_complete', label: 'Heartbeat complete', description: 'Done.', scope: 'workspace' }

  it('reads the groups, each event’s scope, the destinations and whether the caller may change the workspace’s', () => {
    const body = {
      success: true,
      groups: [{ id: 'auto', label: 'Auto and agents', events: [heartbeat] }],
      destinations: DESTINATIONS,
      can_change_workspace: false,
    }

    const read = notificationEventsOf(body)

    expect(read.groups[0].events[0].event_type).toBe('heartbeat_complete')
    expect(read.groups[0].events[0].scope).toBe('workspace')
    expect(read.destinations.map((d) => d.value)).toEqual(['in_app', 'telegram', 'slack', 'webhook', 'silent'])
    expect(read.can_change_workspace).toBe(false)
  })

  it.each([
    null,
    [],
    { groups: [], can_change_workspace: true },
    { groups: [{ id: 'x' }], destinations: [], can_change_workspace: true },
    { groups: [], destinations: [{ value: 'slack', label: 'Slack' }], can_change_workspace: true },
    { groups: [], destinations: [] },
    { groups: [{ id: 'auto', label: 'Auto', events: [{ ...heartbeat, scope: 'team' }] }], destinations: [], can_change_workspace: true },
  ])(
    'refuses a wrong shape with a sentence: %j',
    (body) => {
      expect(() => notificationEventsOf(body)).toThrow('The notification events came back in a shape Settings cannot read.')
    },
  )
})

describe('rowStateOf', () => {
  it('an event with no row is not set and goes to the bell', () => {
    expect(rowStateOf('task_complete', [row('heartbeat_complete', 'slack')], DESTINATIONS)).toEqual({
      chosen: false,
      destination: 'in_app',
      enabled: true,
      notDelivering: null,
      alsoTo: [],
    })
  })

  it('a push row alone is the phone’s switch, not a delivery: still not set', () => {
    expect(rowStateOf('approval_pending', [row('approval_pending', 'push', false)], DESTINATIONS).chosen).toBe(false)
  })

  it('an outside destination with no connected channel is not delivering', () => {
    const state = rowStateOf('heartbeat_complete', [row('heartbeat_complete', 'telegram')], DESTINATIONS)

    expect(state.chosen).toBe(true)
    expect(state.destination).toBe('telegram')
    expect(state.notDelivering?.label).toBe('Telegram')
  })

  it.each([
    ['a connected outside destination', row('heartbeat_complete', 'slack')],
    ['one switched off', row('heartbeat_complete', 'telegram', false)],
    ['the bell', row('heartbeat_complete', 'in_app')],
  ])('%s is not flagged', (_name, stored) => {
    expect(rowStateOf('heartbeat_complete', [stored], DESTINATIONS).notDelivering).toBeNull()
  })

  it('names the other places a stored row also sends it, never a silent or switched-off one', () => {
    const prefs = [row('task_complete', 'in_app'), row('task_complete', 'slack'), row('task_complete', 'silent'),
      row('task_complete', 'webhook', false)]

    expect(rowStateOf('task_complete', prefs, DESTINATIONS).alsoTo).toEqual(['slack'])
  })
})

describe('rowsForChange', () => {
  it('keeps the event’s push rows as they are and replaces every other row with the one chosen', () => {
    const prefs = [row('approval_pending', 'push', false), row('approval_pending', 'in_app'), row('approval_pending', 'telegram'),
      row('task_complete', 'push', true)]

    const rows = rowsForChange(prefs, 'approval_pending', { destination: 'slack', enabled: true })

    expect(rows).toEqual([row('approval_pending', 'push', false), row('approval_pending', 'slack')])
    expect(rows[0]).not.toBe(prefs[0])
  })
})
