'use client'

/**
 * PRD-293 §4.2 — the Platform sections Limits and Logging, not yet rebuilt: the System Settings container's
 * Rate Limiting and Logging sub-tabs, each mounted alone (§4.11: the container is gone). Each reads its own rows
 * (./use-system-settings.ts) and shows the read's failure with Retry, never an empty form. Every other section,
 * and every card "For the whole install", is drawn by its own section (sections/<name>/).
 */
import type { ReactNode } from 'react'
import { AlertCircle, Loader2 } from 'lucide-react'

import { Alert, AlertDescription } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import APIRateLimitingSettingsTab from '@/components/settings/APIRateLimitingSettingsTab'
import SystemLoggingSettingsTab from '@/components/settings/SystemLoggingSettingsTab'

import { categoryProps, useSystemSettings } from './use-system-settings'
import type { SystemSettingsState } from './use-system-settings'

const LOADING_INSTALL_SETTINGS = 'Loading system settings...'

/** The rows' read, then `children` with them; the read's failure with Retry in their place. */
function SystemSettingsBody({ children }: { readonly children: (state: SystemSettingsState) => ReactNode }) {
  const state = useSystemSettings()
  if (state.loading) {
    return (
      <div className="flex items-center justify-center p-8" role="status">
        <Loader2 className="h-8 w-8 animate-spin" aria-hidden="true" />
        <span className="ml-2">{LOADING_INSTALL_SETTINGS}</span>
      </div>
    )
  }
  if (state.error) {
    return (
      <Alert variant="destructive">
        <AlertCircle className="h-4 w-4" />
        <AlertDescription>
          {state.error}
          <Button variant="outline" size="sm" className="ml-2" onClick={() => void state.reload()}>
            Retry
          </Button>
        </AlertDescription>
      </Alert>
    )
  }
  return <>{children(state)}</>
}

export function LimitsBody() {
  return (
    <SystemSettingsBody>
      {(state) => <APIRateLimitingSettingsTab {...categoryProps(state, 'api_rate_limiting')} />}
    </SystemSettingsBody>
  )
}

export function LoggingBody() {
  return (
    <SystemSettingsBody>
      {(state) => <SystemLoggingSettingsTab {...categoryProps(state, 'system_logging')} />}
    </SystemSettingsBody>
  )
}
