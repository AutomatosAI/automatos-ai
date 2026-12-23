'use client'

/**
 * PRD-288 Wave 1 (US-106) — "Request install", for a module this workspace may use that the install
 * does not have (§4.5): files one Task for whoever runs the install, with the change to make, and
 * shows the Task's number. Asking again while it is open files nothing (the server answers the open
 * one), and the button is gone once a request is open: the row then shows its number
 * (sections/modules/module-groups.ts `rowLine`), so this shows the answer's number only until the row is reloaded.
 */
import { useRef } from 'react'

import { Button } from '@/components/ui/button'
import { useRequestModuleInstall } from '@/hooks/use-modules'
import { REQUEST_INSTALL, installRequestedSentence } from '@/lib/modules/labels'
import type { ModuleRow } from '@/lib/modules/types'

export function RequestInstall({ row }: { row: ModuleRow }) {
  const request = useRequestModuleInstall()
  // mutationFn runs after a microtask, so `isLoading` is not set by the time a quick second press lands.
  const sending = useRef(false)

  if (row.install_request) return null
  if (request.data) {
    return (
      <p className="self-center text-xs text-muted-foreground" data-testid="module-install-requested">
        {installRequestedSentence(request.data)}
      </p>
    )
  }

  const send = () => {
    if (sending.current) return
    sending.current = true
    request
      .mutateAsync(row.id)
      .catch(() => undefined) // the hook showed the server's sentence and reloaded a stale row
      .finally(() => {
        sending.current = false
      })
  }

  return (
    <Button size="sm" variant="outline" disabled={request.isLoading} onClick={send}>
      {REQUEST_INSTALL}
    </Button>
  )
}
