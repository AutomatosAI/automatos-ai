'use client'

/**
 * PRD-286 Wave 2 — Disconnect asks first. The confirmation names the agents that use the app and
 * says they keep it assigned but cannot use it until it is connected again.
 *
 * On success the lists refresh (useDisconnectApp): the app leaves Your apps, is back in All apps,
 * and shows under Needs connecting when agents still have it. When the server refuses (a 503 when
 * Composio cannot be reached) its message is shown, nothing on the page changes, and the
 * confirmation stays open to try again (DeleteConfirmation stays open when the confirm throws).
 */
import { toast } from 'sonner'

import { DeleteConfirmation } from '@/components/shared/delete-confirmation'
import { useDisconnectApp } from '@/hooks/use-composio-api'
import type { AppView } from './app-view'
import { DISCONNECT, DISCONNECTED, NOT_DISCONNECTED, disconnectMessage } from './copy'

const FALLBACK_ERROR = 'The app could not be disconnected. Try again.'

interface DisconnectDialogProps {
  readonly app: AppView | null
  readonly onClose: () => void
}

export function DisconnectDialog({ app, onClose }: DisconnectDialogProps) {
  const disconnect = useDisconnectApp()
  if (!app) return null

  const confirm = async () => {
    try {
      await disconnect.mutateAsync(app.name)
      toast(DISCONNECTED, { description: `${app.displayName} is disconnected.` })
    } catch (error) {
      toast.error(NOT_DISCONNECTED, { description: error instanceof Error && error.message ? error.message : FALLBACK_ERROR })
      throw error
    }
  }

  return (
    <DeleteConfirmation
      open={true}
      onOpenChange={(next) => !next && onClose()}
      title={`${DISCONNECT} ${app.displayName}?`}
      description={disconnectMessage(app.displayName, app.agents.map((agent) => agent.name))}
      confirmLabel={DISCONNECT}
      onConfirm={confirm}
    />
  )
}
