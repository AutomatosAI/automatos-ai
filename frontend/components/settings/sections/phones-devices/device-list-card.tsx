'use client'

/**
 * PRD-266 US-005c, PRD-293 §4.5 (the list shape) — the devices GET /api/v1/mobile/devices returns: the caller's
 * own, and for a workspace owner or admin (and the local operator) the workspace's. Empty says so in words; a list
 * the route refused (403: no person stands behind this sign-in) says that, never "none yet". A list that failed
 * to load never reaches here: the section frame shows the failed card with Retry instead.
 */
import { useState } from 'react'

import { SettingsCard } from '@/components/settings/parts/settings-card'
import type { MobileDevice } from '@/hooks/use-mobile-devices'

import { DEVICES_TITLE, LIST_REFUSED, NO_DEVICES, devicesLine } from './copy'
import { DeviceItem } from './device-item'
import { RevokeDeviceDialog } from './revoke-device-dialog'

interface DeviceListCardProps {
  readonly devices: readonly MobileDevice[] | undefined
  /** The route refused this caller a list. */
  readonly refused: boolean
  readonly readOnly: boolean
  /** This install pairs browsers too (local). */
  readonly withBrowsers: boolean
}

const STATE_LINE = 'm-0 py-4 text-sm text-muted-foreground'

function DeviceListBody({ devices, refused, readOnly, onRevoke }: Omit<DeviceListCardProps, 'withBrowsers'> & {
  readonly onRevoke: (device: MobileDevice) => void
}) {
  if (refused) return <p className={STATE_LINE} data-testid="devices-refused">{LIST_REFUSED}</p>
  if (!devices || devices.length === 0) return <p className={STATE_LINE} data-testid="devices-empty">{NO_DEVICES}</p>
  return (
    <ul className="m-0 flex list-none flex-col divide-y divide-border/60 p-0">
      {devices.map((device) => <DeviceItem key={device.id} device={device} readOnly={readOnly} onRevoke={onRevoke} />)}
    </ul>
  )
}

export function DeviceListCard({ devices, refused, readOnly, withBrowsers }: DeviceListCardProps) {
  const [target, setTarget] = useState<MobileDevice | null>(null)
  return (
    <>
      <SettingsCard alwaysOpen title={DEVICES_TITLE} description={devicesLine(withBrowsers)} testId="phones-devices-list">
        <DeviceListBody devices={devices} refused={refused} readOnly={readOnly} onRevoke={setTarget} />
      </SettingsCard>
      <RevokeDeviceDialog target={target} onClose={() => setTarget(null)} />
    </>
  )
}
