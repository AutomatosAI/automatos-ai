'use client'

/**
 * PRD-286 Wave 2 — the one details popup of an app on Tools & Integrations, in two modes.
 *
 * - Not connected: what the Marketplace's popup showed, read-only, and Connect at the bottom for an
 *   owner or admin (anyone else reads who can connect; while the role loads, neither shows).
 * - Connected: the features with their on and off switches, Save Changes, and Disconnect at the
 *   bottom (which asks first: disconnect-dialog.tsx). These need `workspace:manage`, so anyone but an
 *   owner or admin sees the switches read-only and the line that says who can (nothing while the
 *   role loads).
 *
 * Both modes read the app's tools from `GET /api/tools/{app}/actions` (use-app-actions.ts).
 *
 * PRD-286 W5: an app whose sign-in expired opens in the not-connected mode, with a line that says so,
 * and its Connect reads Reconnect (the same connect). Disconnect sits beside it (the same confirmation
 * as a connected app's), so an expired app nobody wants any more can leave Needs connecting.
 */
import { useEffect, useState } from 'react'
import { ExternalLink, Loader2 } from 'lucide-react'
import { toast } from 'sonner'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { ToolLogo } from '@/components/ui/tool-logo'
import { AppFeatureTabs, AppOverview } from './app-details-lists'
import type { DetailsTab } from './app-details-lists'
import { firstCategory } from './app-view'
import type { AppView } from './app-view'
import {
  ASK_TO_CONNECT, ASK_TO_MANAGE, CONNECT, CONNECTING, DISCONNECT, NO_AGENT_USES_YET, RECONNECT,
  WHO_CAN_USE_TITLE, expiredDetail,
} from './copy'
import { isShopifyApp, ShopifyPcdPicker } from './shopify-pcd-picker'
import type { ConnectPermission } from './use-tools-connect'
import { useAppActions } from './use-app-actions'
import type { AppActionsState } from './use-app-actions'

export interface ToolDetailsModalProps {
  readonly app: AppView | null
  readonly onClose: () => void
  readonly permission: ConnectPermission
  /** The app being connected, if any. */
  readonly connecting: string | null
  readonly onConnect: (app: AppView) => void
  readonly onDisconnect: (app: AppView) => void
}

function SaveChanges({ state, onSaved }: { state: AppActionsState; onSaved: () => void }) {
  const [saving, setSaving] = useState(false)
  const save = async () => {
    setSaving(true)
    try {
      const count = await state.save()
      toast('Settings Saved', { description: `${count} features enabled.` })
      onSaved()
    } catch (error) {
      toast.error('Error', { description: `Failed to save: ${error instanceof Error ? error.message : 'Unknown error'}` })
    } finally {
      setSaving(false)
    }
  }
  return (
    <Button size="sm" variant="outline" className="mr-8" onClick={save} disabled={saving || !state.canSave}>
      Save Changes
    </Button>
  )
}

type FooterProps = Omit<ToolDetailsModalProps, 'app' | 'onClose'> & { app: AppView }

function DisconnectButton({ app, onDisconnect }: Pick<FooterProps, 'app' | 'onDisconnect'>) {
  return (
    <Button variant="outline" onClick={() => onDisconnect(app)} className="flex-1 hover:border-destructive/50 text-destructive">
      {DISCONNECT}
    </Button>
  )
}

function ConnectButton({ app, connecting, onConnect }: Pick<FooterProps, 'app' | 'connecting' | 'onConnect'>) {
  const mine = connecting === app.name
  const verb = app.expired ? RECONNECT : CONNECT
  return (
    <Button variant="outline" onClick={() => onConnect(app)} disabled={connecting !== null} className="flex-1">
      {mine ? <Loader2 className="w-4 h-4 mr-2 animate-spin" /> : <ExternalLink className="w-4 h-4 mr-2" />}
      {mine ? CONNECTING : verb}
    </Button>
  )
}

/** An expired app offers Disconnect beside Reconnect, so one nobody wants any more can be let go. */
function DetailsFooter({ app, permission, connecting, onConnect, onDisconnect }: FooterProps) {
  if (permission === 'unknown') return <div data-testid="connect-pending" aria-hidden="true" className="flex-1 h-10" />
  if (permission === 'no') {
    return (
      <p data-testid="ask-to-connect" className="flex-1 text-sm text-muted-foreground text-center">
        {app.connected ? ASK_TO_MANAGE : ASK_TO_CONNECT}
      </p>
    )
  }
  if (app.connected) return <DisconnectButton app={app} onDisconnect={onDisconnect} />
  const connect = <ConnectButton app={app} connecting={connecting} onConnect={onConnect} />
  if (!app.expired) return connect
  return (
    <>
      {connect}
      <DisconnectButton app={app} onDisconnect={onDisconnect} />
    </>
  )
}

function ExpiredLine({ app }: { app: AppView }) {
  if (!app.expired || app.connected) return null
  return (
    <p data-testid="sign-in-expired" role="status" className="rounded-lg border border-warning/40 bg-warning/10 p-3 text-sm text-warning">
      {expiredDetail(app.displayName)}
    </p>
  )
}

function ConnectedAgentsSummary({ app }: { app: AppView }) {
  if (!app.connected) return null
  const names = app.agents.map((a) => a.name)
  return (
    <div data-testid="tool-details-agents" className="rounded-lg border border-border/50 bg-muted/30 px-3 py-2 text-xs">
      <span className="font-medium text-foreground">{WHO_CAN_USE_TITLE}: </span>
      <span className="text-muted-foreground">
        {names.length > 0 ? names.join(', ') : NO_AGENT_USES_YET}
      </span>
    </div>
  )
}

export function ToolDetailsModal({ app, onClose, ...actions }: ToolDetailsModalProps) {
  const open = app !== null
  const appName = app?.name ?? null
  const [tab, setTab] = useState<DetailsTab>('features')
  const state = useAppActions(appName, open)
  useEffect(() => setTab('features'), [appName])

  if (!app) return null
  // Saving the switches and Disconnect need `workspace:manage`: offered only to an owner or admin.
  const editable = app.connected && actions.permission === 'yes'
  return (
    <Dialog open={open} onOpenChange={(next) => !next && onClose()}>
      <DialogContent size="md" data-testid="tool-details" data-mode={app.connected ? 'connected' : 'catalogue'}>
        <DialogHeader>
          <div className="flex items-center justify-between">
            <DialogTitle className="flex items-center gap-3 text-xl">
              <ToolLogo logo={app.logo} name={app.displayName} size={48} showBackground={true} />
              <div>
                <div className="flex items-center gap-2">
                  <span className="gradient-text">{app.displayName}</span>
                  <Badge variant="outline" className="text-xs">{firstCategory(app)}</Badge>
                </div>
                <p className="text-sm text-muted-foreground font-normal">
                  {app.connected ? <span className="text-[hsl(var(--success))]">Connected</span> : 'Not connected'}
                </p>
              </div>
            </DialogTitle>
            {editable && tab === 'features' && <SaveChanges state={state} onSaved={onClose} />}
          </div>
        </DialogHeader>
        <div className="flex-1 overflow-y-auto pt-4 space-y-6">
          <ExpiredLine app={app} />
          <ConnectedAgentsSummary app={app} />
          {isShopifyApp(app.name) && (
            <ShopifyPcdPicker
              canManage={actions.permission === 'yes'}
              connecting={actions.connecting === app.name}
              onQuickOAuth={!app.connected ? () => actions.onConnect(app) : undefined}
            />
          )}
          <AppOverview app={app} />
          <AppFeatureTabs app={app} state={state} tab={tab} onTab={setTab} editable={editable} />
        </div>
        <div className="border-t border-border/40 pt-4 flex gap-3">
          <DetailsFooter app={app} {...actions} />
        </div>
      </DialogContent>
    </Dialog>
  )
}
