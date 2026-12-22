'use client'

/**
 * PRD-288 Wave 1 (US-104, US-106) — "Switch on", for a module the install has and this workspace may use.
 *
 * Before anything happens the dialog shows what the module's key will be allowed to do (every scope,
 * with the label Settings › API keys gives it), its permission keys and its parts. Confirming sends
 * exactly the scopes shown: `row` is the module as it was when the dialog opened, so a list reloaded
 * behind an open dialog cannot change what the person agreed to. The server asks for a fresh sign-in
 * (useStepUp), then mints the key and answers its secret once. The secret goes up to the list
 * (`onKeyMinted`), which shows it once in the API keys' own "created" dialog: this button is gone as
 * soon as the reloaded row says "on", and the secret must outlive it. A module with no scopes mints no key.
 *
 * A refusal shows the server's sentence (use-modules.ts). One that means the row is out of date (the
 * scopes changed since it was shown) also reloads the rows and closes the dialog, so the next try
 * shows the new scopes first.
 */
import { useRef, useState } from 'react'
import { toast } from 'sonner'

import { Button } from '@/components/ui/button'
import { isStaleModuleRefusal, useSwitchModuleOn } from '@/hooks/use-modules'
import { SWITCHED_ON, SWITCH_ON } from '@/lib/modules/labels'
import type { ModuleRow } from '@/lib/modules/types'

import { SwitchOnDialog } from './switch-on-dialog'

interface SwitchOnProps {
  readonly row: ModuleRow
  /** Called with the new key's secret, once, when switching on minted one. */
  readonly onKeyMinted: (secret: string) => void
}

export function SwitchOn({ row, onKeyMinted }: SwitchOnProps) {
  const switchOn = useSwitchModuleOn()
  const [shown, setShown] = useState<ModuleRow | null>(null)
  // mutationFn runs after a microtask, so `isLoading` is not set by the time a quick second press lands.
  const sending = useRef(false)

  const confirm = async () => {
    if (!shown || sending.current) return
    sending.current = true
    try {
      const answer = await switchOn.mutateAsync({ moduleId: shown.id, scopes: shown.scopes })
      setShown(null)
      if (answer.key) onKeyMinted(answer.key.secret)
      else toast.success(SWITCHED_ON)
    } catch (error) {
      if (isStaleModuleRefusal(error)) setShown(null) // the hook showed the server's sentence
    } finally {
      sending.current = false
    }
  }

  return (
    <>
      <Button size="sm" onClick={() => setShown(row)}>
        {SWITCH_ON}
      </Button>
      <SwitchOnDialog row={shown} busy={switchOn.isLoading} onConfirm={confirm} onClose={() => setShown(null)} />
    </>
  )
}
