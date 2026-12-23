'use client'

/**
 * PRD-266 US-005c, US-019b; PRD-293 §4.5 (the list shape) — one device in Settings → Phones & devices: its kind
 * as a tile, its name, whose it is (another person's, for an owner or admin), its facts line, why push is off,
 * the push switch on the caller's own active phone, and Revoke on an active device. A device that is no longer
 * active says its state in place of Revoke. Read-only draws the facts and no control.
 */
import { Monitor, Smartphone } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { DESTRUCTIVE_OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import type { MobileDevice } from '@/hooks/use-mobile-devices'

import { REVOKE, revokeLabel } from './copy'
import { ACTIVE, WEB_PLATFORM, deviceFacts, deviceName, hasPushSwitch, pushOffReason } from './device-facts'
import { DevicePushSwitch } from './device-push-switch'

interface DeviceItemProps {
  readonly device: MobileDevice
  readonly readOnly: boolean
  readonly onRevoke: (device: MobileDevice) => void
}

function DeviceTile({ platform }: { readonly platform: string | null }) {
  const Icon = platform === WEB_PLATFORM ? Monitor : Smartphone
  return (
    <span aria-hidden="true" className="grid h-9 w-9 shrink-0 place-items-center rounded-lg bg-muted/60 text-foreground">
      <Icon className="h-4 w-4" />
    </span>
  )
}

function DeviceAction({ device, name, readOnly, onRevoke }: DeviceItemProps & { readonly name: string }) {
  if (device.status !== ACTIVE) {
    return <span className="text-[12.5px] font-medium capitalize text-muted-foreground">{device.status}</span>
  }
  if (readOnly) return null
  return (
    <Button
      type="button" variant="outline" className={DESTRUCTIVE_OUTLINE_BUTTON}
      onClick={() => onRevoke(device)} aria-label={revokeLabel(name)}
    >
      {REVOKE}
    </Button>
  )
}

export function DeviceItem({ device, readOnly, onRevoke }: DeviceItemProps) {
  const name = deviceName(device)
  const reason = pushOffReason(device)
  return (
    <li className="flex flex-wrap items-center gap-x-3.5 gap-y-2 py-4" data-testid={`device-${device.id}`}>
      <DeviceTile platform={device.platform} />
      <div className="flex min-w-[12rem] flex-1 flex-col gap-0.5">
        <div className="flex min-w-0 items-baseline gap-2">
          <p className="m-0 truncate text-sm font-medium text-foreground">{name}</p>
          {device.owner_label && <span className="truncate text-xs text-muted-foreground">{device.owner_label}</span>}
        </div>
        <p className="m-0 text-[12.5px] leading-normal text-muted-foreground">{deviceFacts(device)}</p>
        {reason && <p className="m-0 text-[12.5px] leading-normal text-muted-foreground">{reason}</p>}
        {!readOnly && hasPushSwitch(device) && <DevicePushSwitch device={device} name={name} />}
      </div>
      <DeviceAction device={device} name={name} readOnly={readOnly} onRevoke={onRevoke} />
    </li>
  )
}
