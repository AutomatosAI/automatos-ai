'use client'

import { AlertTriangle, CheckCircle2 } from 'lucide-react'

import { HEALTH_BADGE, type ConnectorConnectionView } from './connector-types'

interface Props {
  connections: ConnectorConnectionView[]
}

export function ConnectorConnectionsList({ connections }: Props) {
  return (
    <div className="space-y-2">
      <h3 className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
        In-Core Connections ({connections.length})
      </h3>
      {connections.length === 0 ? (
        <p className="text-xs text-muted-foreground">
          No GitHub App, OAuth2 PKCE, or API key credentials configured yet.
        </p>
      ) : (
        <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
          {connections.map((conn) => {
            const badge = HEALTH_BADGE[conn.health] ?? HEALTH_BADGE.needs_test
            return (
              <div
                key={conn.id}
                className="flex items-center justify-between rounded-lg border border-border px-3 py-2"
              >
                <div className="min-w-0">
                  <div className="truncate text-sm font-medium">{conn.name}</div>
                  <div className="text-[11px] text-muted-foreground">{conn.driver_label}</div>
                </div>
                <span
                  className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium ${badge.cls}`}
                >
                  {conn.health === 'connected' ? (
                    <CheckCircle2 className="h-3 w-3" />
                  ) : (
                    <AlertTriangle className="h-3 w-3" />
                  )}
                  {badge.label}
                </span>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}
