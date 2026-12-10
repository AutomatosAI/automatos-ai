'use client'

/**
 * Core Issue #1840 — "Rotate key", for an enabled module with a service key: confirms the zero-downtime
 * rotation (new key shown once, previous key stays active until revoked), goes through step-up auth
 * (`useRotateModuleKey`), and hands the newly minted secret up to `onKeyMinted` for one-time display.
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
import { isStaleModuleRefusal, useRotateModuleKey } from '@/hooks/use-modules'
import {
  ROTATE_KEY,
  ROTATE_KEY_CONFIRM,
  ROTATE_KEY_SCOPES_NOTE,
  rotateKeySentence,
  rotateReplacesPreviousSentence,
  scopesChanged,
} from '@/lib/modules/labels'
import type { ModuleRow } from '@/lib/modules/types'

interface RotateKeyProps {
  readonly row: ModuleRow
  /** Called with the rotated key's secret, once, after the server mints it. */
  readonly onKeyMinted: (secret: string, rotated?: boolean) => void
}

export function RotateKey({ row, onKeyMinted }: RotateKeyProps) {
  const rotateKey = useRotateModuleKey()
  const [open, setOpen] = useState(false)
  const sending = useRef(false)

  const confirm = async () => {
    if (sending.current) return
    sending.current = true
    try {
      const answer = await rotateKey.mutateAsync(row.id)
      setOpen(false)
      onKeyMinted(answer.key.secret, true)
    } catch (error) {
      if (isStaleModuleRefusal(error)) setOpen(false)
    } finally {
      sending.current = false
    }
  }

  return (
    <>
      <Button size="sm" variant="outline" onClick={() => setOpen(true)}>
        {ROTATE_KEY}
      </Button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent className="sm:max-w-sm" data-testid="module-rotate-key-dialog">
          <DialogHeader>
            <DialogTitle>Rotate key for {row.name}?</DialogTitle>
            <DialogDescription>{rotateKeySentence(row)}</DialogDescription>
          </DialogHeader>
          {row.key?.previous && (
            <p className="text-sm text-muted-foreground" data-testid="module-rotate-replaces-previous">
              {rotateReplacesPreviousSentence(row.key.previous.prefix)}
            </p>
          )}
          {scopesChanged(row) && (
            <p className="text-sm text-muted-foreground" data-testid="module-rotate-scopes-note">
              {ROTATE_KEY_SCOPES_NOTE}
            </p>
          )}
          <DialogFooter>
            <Button variant="outline" onClick={() => setOpen(false)} disabled={rotateKey.isLoading}>
              Cancel
            </Button>
            <Button onClick={confirm} disabled={rotateKey.isLoading}>
              {ROTATE_KEY_CONFIRM}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </>
  )
}
