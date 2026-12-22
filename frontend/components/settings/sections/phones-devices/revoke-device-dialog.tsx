'use client'

/**
 * PRD-266 US-005c, PRD-293 §4.5 — Revoke asks first, saying what it does to that kind of device, then calls
 * DELETE /api/v1/mobile/devices/{id} as a save made at once. On success the box closes and the list is read
 * again (a revoked device stays listed as revoked); a refusal keeps the box open and says why.
 */
import { Button } from '@/components/ui/button'
import {
  Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle,
} from '@/components/ui/dialog'
import { OUTLINE_BUTTON, PART_BUTTON } from '@/components/settings/parts/chips'
import { CANCEL } from '@/components/settings/parts/parts-copy'
import { RefusedLine } from '@/components/settings/parts/save-status'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { useRevokeDevice, type MobileDevice } from '@/hooks/use-mobile-devices'

import { REVOKE, REVOKE_EFFECT, REVOKE_EFFECT_OTHER, REVOKE_FAILED, THIS_DEVICE, revokeTitle } from './copy'
import { deviceName } from './device-facts'

interface RevokeDeviceDialogProps {
  /** The device asked about; null while the box is shut. */
  readonly target: MobileDevice | null
  readonly onClose: () => void
}

export function RevokeDeviceDialog({ target, onClose }: RevokeDeviceDialogProps) {
  const revoke = useRevokeDevice()
  const save = useInstantSave()
  const close = () => {
    save.reset()
    onClose()
  }
  const confirm = async (device: MobileDevice) => {
    if (await save.run(async () => { await revoke.mutateAsync(device.id) }, REVOKE_FAILED)) close()
  }

  return (
    <Dialog open={target !== null} onOpenChange={(open) => { if (!open) close() }}>
      <DialogContent className="sm:max-w-sm">
        <DialogHeader>
          <DialogTitle>{revokeTitle(target ? deviceName(target) : THIS_DEVICE)}</DialogTitle>
          <DialogDescription>{target ? REVOKE_EFFECT[target.kind] ?? REVOKE_EFFECT_OTHER : ''}</DialogDescription>
        </DialogHeader>
        <RefusedLine save={save} />
        <DialogFooter className="gap-2">
          <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={close}>{CANCEL}</Button>
          <Button
            type="button" variant="destructive" className={PART_BUTTON} disabled={save.phase === 'saving'}
            onClick={() => { if (target) void confirm(target) }}
          >
            {REVOKE}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
