'use client'

/**
 * PRD-266 US-019b (K15), PRD-293 §4.5 — the push switch on the caller's own active phone. It saves at once
 * (PATCH /api/v1/mobile/devices/{id} {push_enabled}), says "Saved" beside it for a moment, and on a refusal moves
 * back and says why under it. A phone that never registered an Expo token refuses push on (409
 * push_token_missing): the app has to open on it first, and the line says so.
 */
import { useEffect, useId, useState } from 'react'

import { FOCUS_RING } from '@/components/settings/parts/chips'
import { OFF, ON } from '@/components/settings/parts/parts-copy'
import { RefusedLine, SavedWord } from '@/components/settings/parts/save-status'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { DraftRefusal } from '@/components/shared/page/draft/draft-model'
import { Switch } from '@/components/ui/switch'
import { isPushTokenMissing, useSetDevicePush, type MobileDevice } from '@/hooks/use-mobile-devices'
import { cn } from '@/lib/utils'

import { PUSH_CHANGE_FAILED, PUSH_SWITCH_TEXT, PUSH_TOKEN_MISSING_LINE, pushSwitchLabel } from './copy'

/** Waits for the PATCH; a phone with no push token is refused in this switch's own words. */
async function pushSaved(saving: Promise<unknown>): Promise<void> {
  try {
    await saving
  } catch (error) {
    throw isPushTokenMissing(error) ? new DraftRefusal(PUSH_TOKEN_MISSING_LINE) : error
  }
}

interface DevicePushSwitchProps {
  readonly device: MobileDevice
  /** The name the item shows, so the switch says whose notifications it turns. */
  readonly name: string
}

export function DevicePushSwitch({ device, name }: DevicePushSwitchProps) {
  const setPush = useSetDevicePush()
  const save = useInstantSave()
  const switchId = useId()
  /** The state while a save is on its way, or after it was made and before the list is read again. */
  const [moved, setMoved] = useState<boolean | null>(null)
  useEffect(() => setMoved(null), [device.push_enabled])
  const shown = moved ?? device.push_enabled

  const change = async (next: boolean) => {
    setMoved(next)
    const made = await save.run(
      () => pushSaved(setPush.mutateAsync({ deviceId: device.id, pushEnabled: next })), PUSH_CHANGE_FAILED,
    )
    if (!made) setMoved(null)
  }

  return (
    <div className="flex flex-col gap-1 pt-1.5">
      <div className="flex flex-wrap items-center gap-2.5">
        <Switch
          id={switchId}
          aria-label={pushSwitchLabel(name)}
          checked={shown}
          disabled={save.phase === 'saving'}
          onCheckedChange={(next) => { void change(next) }}
          className={cn('data-[state=checked]:bg-success', FOCUS_RING)}
        />
        <label htmlFor={switchId} className="text-[12.5px] text-muted-foreground">{PUSH_SWITCH_TEXT}</label>
        <span className="text-[12.5px] font-medium text-foreground">{shown ? ON : OFF}</span>
        <SavedWord save={save} />
      </div>
      <RefusedLine save={save} />
    </div>
  )
}
