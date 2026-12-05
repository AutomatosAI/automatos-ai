/**
 * PRD-266 US-005c, US-019b — what a device's item says, from one row of GET /api/v1/mobile/devices: its name,
 * its facts line ("iOS · Last seen 5 minutes ago · Push on"), why push is off, and whether it has a push switch.
 *
 * An owner or admin also sees other people's devices; each such row carries `owner_label`, so a row without it
 * is the caller's own. Only the caller's own active phone has a switch: PATCH is the device's person only, and a
 * paired browser gets no pushes.
 */
import type { MobileDevice } from '@/hooks/use-mobile-devices'
import { formatTimestamp } from '@/lib/utils'

import {
  NOT_SEEN_YET, OTHER_PLATFORM, PLATFORM_LABELS, PUSH_OFF, PUSH_OFF_REASONS, PUSH_ON, UNNAMED_DEVICE, lastSeen,
} from './copy'

export const ACTIVE = 'active'
export const WEB_PLATFORM = 'web'
/** The platforms Expo pushes to. */
const PUSH_PLATFORMS: ReadonlySet<string> = new Set(['ios', 'android'])

export function deviceName(device: MobileDevice): string {
  return device.name || UNNAMED_DEVICE
}

/** "iOS · Last seen 5 minutes ago · Push on" */
export function deviceFacts(device: MobileDevice): string {
  const platform = (device.platform && PLATFORM_LABELS[device.platform]) || OTHER_PLATFORM
  const seen = device.last_seen_at ? lastSeen(formatTimestamp(device.last_seen_at)) : NOT_SEEN_YET
  return `${platform} · ${seen} · ${device.push_enabled ? PUSH_ON : PUSH_OFF}`
}

/** Why push is off, in words; null while it is on or the reason is not one Studio knows. */
export function pushOffReason(device: MobileDevice): string | null {
  if (device.push_enabled || !device.push_disabled_reason) return null
  return PUSH_OFF_REASONS[device.push_disabled_reason] ?? null
}

/** The caller's own (no owner_label), active phone: the one kind of item with a push switch. */
export function hasPushSwitch(device: MobileDevice): boolean {
  return !device.owner_label && device.status === ACTIVE && PUSH_PLATFORMS.has(device.platform ?? '')
}
