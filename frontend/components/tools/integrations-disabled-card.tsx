/**
 * PRD-233 S2 — the honest integration states for the Tools page.
 *
 * Without a Composio key the backend offers NO Composio tools to agents and
 * the marketplace grid is empty. Rendering an empty grid would be a lie about
 * what the platform can do; this card says why and how to fix it. Native
 * platform tools are unaffected, so the rest of the page still renders.
 *
 * A keyed boot with an EMPTY catalogue is the other empty-grid case: the
 * backend syncs the catalogue itself on that boot, so the card says
 * "syncing" (or "last sync failed") instead of nothing. A failed sync names
 * its reason when the backend has one for people: Composio rejecting the key.
 */
'use client'

import React from 'react'
import { PlugZap, RefreshCw } from 'lucide-react'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import type { IntegrationsStatus } from '@/hooks/use-tools-api'
import { isSaaS } from '@/lib/auth-edition'

export const INTEGRATIONS_DISABLED_NO_KEY_TITLE =
  'Integrations are disabled — no Composio API key is configured.'
export const INTEGRATIONS_DISABLED_TITLE = 'Integrations are disabled.'
export const CATALOGUE_SYNCING_TITLE = 'Integration catalogue is syncing.'
export const CATALOGUE_SYNC_FAILED_TITLE = 'Integration catalogue sync failed.'

interface IntegrationsDisabledCardProps {
  /** `undefined` while loading — nothing renders until the state is known. */
  status: IntegrationsStatus | undefined
}

export function IntegrationsDisabledCard({ status }: IntegrationsDisabledCardProps) {
  if (!status) return null
  if (status.edition_disabled) return null

  const selfHosted = !isSaaS

  if (!status.available) {
    const title = selfHosted
      ? status.key_configured
        ? INTEGRATIONS_DISABLED_TITLE
        : INTEGRATIONS_DISABLED_NO_KEY_TITLE
      : INTEGRATIONS_DISABLED_TITLE
    const inBoundaryList =
      status.partner_tools_enabled === false
        ? 'Remote MCP servers and Coding Sandboxes'
        : 'Custom Connectors, Remote MCP servers, and Coding Sandboxes'
    return (
      <Alert data-testid="integrations-disabled" className="border-[hsl(var(--warning))]/40">
        <PlugZap className="h-4 w-4" />
        <AlertTitle>{title}</AlertTitle>
        <AlertDescription className="space-y-1">
          {selfHosted ? (
            <>
              <p>
                Add <code>COMPOSIO_KEY</code> to <code>.env</code>, then{' '}
                <code>docker compose up -d backend</code>; the catalogue syncs automatically on boot,
                or press <strong>Sync</strong> on this page.
              </p>
              {status.reason ? <p className="text-muted-foreground">Reason: {status.reason}</p> : null}
              <p className="text-muted-foreground">
                Native platform tools keep working — along with {inBoundaryList} below. Only the managed Composio catalogue is off.
              </p>
            </>
          ) : (
            <>
              <p>
                Managed app integrations are currently unavailable for this workspace. Retry shortly
                or contact support if this persists.
              </p>
              <p className="text-muted-foreground">
                Native platform tools keep working — along with {inBoundaryList} below.
              </p>
            </>
          )}
        </AlertDescription>
      </Alert>
    )
  }

  if (status.apps_cached > 0) return null

  const failed = status.sync_status === 'failed'
  return (
    <Alert data-testid={failed ? 'integrations-sync-failed' : 'integrations-syncing'}>
      <RefreshCw className="h-4 w-4" />
      <AlertTitle>{failed ? CATALOGUE_SYNC_FAILED_TITLE : CATALOGUE_SYNCING_TITLE}</AlertTitle>
      <AlertDescription className="space-y-1">
        {failed ? (
          selfHosted ? (
            <>
              <p>
                The last catalogue sync did not complete — check that <code>COMPOSIO_KEY</code> is valid
                (backend logs carry the error), then run Sync or restart the backend.
              </p>
              {status.sync_error ? <p className="text-muted-foreground">Reason: {status.sync_error}</p> : null}
            </>
          ) : (
            <p>
              The managed app catalogue could not be refreshed right now. Retry shortly or contact
              support if this persists.
            </p>
          )
        ) : selfHosted ? (
          <p>
            A Composio key is configured and the catalogue is being fetched in the background (first
            keyed boot). Refresh this page in a minute.
          </p>
        ) : (
          <p>
            The managed app catalogue is being refreshed in the background. Refresh this page in a
            minute.
          </p>
        )}
      </AlertDescription>
    </Alert>
  )
}
