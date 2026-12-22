'use client'

/**
 * PRD-266 US-005c, PRD-293 §4.5 — Revoke asks first, saying what it does to that kind of device, then calls
 * DELETE /api/v1/mobile/devices/{id} as a save made at once. On success the box closes and the list is read
 * again (a revoked device stays listed as revoked); a refusal keeps the box open and says why.
 */
import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { RefusedLine } from '@/components/settings/parts/save-status'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { useRevokeDevice, type MobileDevice } from '@/hooks/use-mobile-devices'

import { REVOKE, REVOKE_EFFECT, REVOKE_EFFECT_OTHER, REVOKE_FAILED, revokeTitle } from './copy'
import { deviceName } from './device-facts'

interface RevokeDeviceDialogProps {
  /** The device asked about; null while the box is shut. */
  readonly target: MobileDevice | null
  readonly onClose: () => void
}

export function RevokeDeviceDialog({ target, onClose }: RevokeDeviceDialogProps) {
  const revoke = useRevokeDevice()
  const save = useInstantSave()
  if (target === null) return null
  const close = () => {
    save.reset()
    onClose()
  }
  const confirm = async () => {
    if (!(await save.run(async () => { await revoke.mutateAsync(target.id) }, REVOKE_FAILED))) throw new Error(REVOKE_FAILED)
  }

  return (
    <DeleteConfirmation
      open onOpenChange={(next) => { if (!next) close() }} title={revokeTitle(deviceName(target))}
      description={REVOKE_EFFECT[target.kind] ?? REVOKE_EFFECT_OTHER} confirmLabel={REVOKE} onConfirm={confirm}
    >
      <RefusedLine save={save} />
    </DeleteConfirmation>
  )
}
