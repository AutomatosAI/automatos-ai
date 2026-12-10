'use client'

/**
 * Core Issue #1840 — "Revoke previous key", shown while a rotated module still has an active previous
 * overlap key: confirms that the previous key stops working immediately while the current key stays active.
 */
import { useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { isStaleModuleRefusal, useRevokePreviousModuleKey } from '@/hooks/use-modules'
import {
  REVOKE_PREVIOUS_KEY,
  REVOKE_PREVIOUS_KEY_CONFIRM,
  revokePreviousKeySentence,
} from '@/lib/modules/labels'
import type { ModuleRow } from '@/lib/modules/types'

export function RevokePreviousKey({ row }: { readonly row: ModuleRow }) {
  const revokePrevious = useRevokePreviousModuleKey()
  const [open, setOpen] = useState(false)
  const sending = useRef(false)
  const previous = row.key?.previous
  if (!row.key || !previous) return null

  const confirm = async () => {
    if (sending.current) return
    sending.current = true
    try {
      await revokePrevious.mutateAsync({ moduleId: row.id, previousKeyId: previous.id })
      setOpen(false)
    } catch (error) {
      if (isStaleModuleRefusal(error)) setOpen(false)
    } finally {
      sending.current = false
    }
  }

  return (
    <>
      <Button size="sm" variant="outline" onClick={() => setOpen(true)} data-testid="module-revoke-previous-key-btn">
        {REVOKE_PREVIOUS_KEY}
      </Button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent className="sm:max-w-sm" data-testid="module-revoke-previous-key-dialog">
          <DialogHeader>
            <DialogTitle>Revoke previous key for {row.name}?</DialogTitle>
            <DialogDescription>
              {revokePreviousKeySentence(previous.prefix, row.key.prefix, previous.expires_at)}
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button variant="outline" onClick={() => setOpen(false)} disabled={revokePrevious.isLoading}>
              Cancel
            </Button>
            <Button variant="destructive" onClick={confirm} disabled={revokePrevious.isLoading}>
              {REVOKE_PREVIOUS_KEY_CONFIRM}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  )
}
