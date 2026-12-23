'use client'

import Link from 'next/link'
import { AlertTriangle, CheckCircle2, RefreshCw } from 'lucide-react'

import { HEALTH_BADGE, type ConnectorConnectionView } from './connector-types'
import { ADD_CONNECTION, NO_CONNECTIONS } from './developer-copy'
import { NoneYet } from './developer-parts'

const TESTABLE_DRIVERS = new Set(['generic_api', 'github_api'])

interface Props {
  connections: ConnectorConnectionView[]
  testingId?: number | null
  onTest?: (conn: ConnectorConnectionView) => void
  /** Opens the form that adds one; null while it is open. */
  onAdd: (() => void) | null
}

export function ConnectorConnectionsList({ connections, testingId, onTest, onAdd }: Props) {
  return (
    <div className="space-y-2">
      <h3 className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
        Connections ({connections.length})
      </h3>
      {connections.length === 0 ? (
        <NoneYet text={NO_CONNECTIONS} action={ADD_CONNECTION} onAdd={onAdd} />
      ) : (
        <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
          {connections.map((conn) => {
            const badge = HEALTH_BADGE[conn.health] ?? HEALTH_BADGE.needs_test
            const isTesting = testingId === conn.id
            return (
              <div
                key={conn.id}
                className="flex items-center justify-between gap-2 rounded-lg border border-border px-3 py-2"
              >
                <div className="min-w-0">
                  <Link
                    href={`/settings/credentials?open=${conn.id}`}
                    className="block truncate text-sm font-medium hover:underline"
                  >
                    {conn.name}
                  </Link>
                  <div className="truncate text-[11px] text-muted-foreground">
                    {conn.driver_label}
                    {conn.test_message ? ` · ${conn.test_message}` : ''}
                  </div>
                </div>
                <div className="flex shrink-0 items-center gap-1.5">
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
                  {onTest && TESTABLE_DRIVERS.has(conn.driver) && (
                    <button
                      type="button"
                      disabled={isTesting}
                      onClick={() => onTest(conn)}
                      aria-label={`Test connection ${conn.name}`}
                      title={`Test connection "${conn.name}"`}
                      className="rounded border border-border px-1.5 py-0.5 text-[11px] text-muted-foreground hover:bg-muted hover:text-foreground disabled:opacity-50"
                    >
                      {isTesting ? <RefreshCw className="h-3 w-3 animate-spin" /> : 'Test'}
                    </button>
                  )}
                </div>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}
