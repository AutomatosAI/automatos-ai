'use client'

import { Loader2, Server, XCircle } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { useWhereCallsGo, type CallerRow, type CallerState, type WhereCallsGo } from './use-where-calls-go'

export const NO_SERVER_TEXT = 'No model server is set for this install'
export const SERVER_SET_UP_TEXT = 'Your own model server is set up'
export const OWN_SERVER_MARK = 'On your own server'
export const REFUSED_TEXT = "Refused by this install's model lock"
export const UNREADABLE_TEXT = 'Could not be read'

/** The words for a caller that does not run on a provider now; 'on' shows its provider and model. */
const STATE_TEXT: Partial<Record<CallerState, string>> = {
  not_set: 'Not set',
  off: 'Off',
  refused: REFUSED_TEXT,
  unreadable: UNREADABLE_TEXT,
}

export function ownServerLine(own: WhereCallsGo['own_server']): string {
  if (!own.configured) return NO_SERVER_TEXT
  return own.host ? `Your own model server: ${own.host}` : SERVER_SET_UP_TEXT
}

function usedNow(caller: CallerRow): string {
  const text = STATE_TEXT[caller.state]
  if (text) return text
  return [caller.provider_label ?? caller.provider, caller.model].filter(Boolean).join(' · ') || 'Not set'
}

function CallerItem({ caller }: { caller: CallerRow }) {
  return (
    <li
      data-testid={`where-calls-go-${caller.key}`}
      className="flex items-start justify-between gap-3 rounded-md border border-border/30 px-3 py-2"
    >
      <div className="min-w-0">
        <p className="text-sm font-medium">{caller.label}</p>
        <p className="text-xs text-muted-foreground">{usedNow(caller)}</p>
        <p className="text-xs text-muted-foreground">To change it: {caller.set_by}</p>
      </div>
      {caller.on_own_server && (
        <Badge variant="outline" className="shrink-0 text-xs text-success border-success/30">
          {OWN_SERVER_MARK}
        </Badge>
      )}
    </li>
  )
}

export function WhereCallsGoCard() {
  const { data, isLoading, isError, error, refetch } = useWhereCallsGo()
  // The list is the install's own settings: someone who may not read them sees no card at all.
  if (error?.status === 403) return null

  return (
    <Card className="glass-card border-border/40">
      <CardHeader className="pb-3">
        <div className="flex items-center gap-2">
          <Server className="h-4 w-4 text-muted-foreground" />
          <CardTitle className="text-base">Where model calls go</CardTitle>
        </div>
        <CardDescription className="text-xs">
          Each part of the platform that calls a model, and the provider it uses now.
        </CardDescription>
      </CardHeader>
      <CardContent className="pt-0">
        {isLoading ? (
          <div className="flex items-center justify-center py-10">
            <Loader2 className="h-5 w-5 animate-spin text-muted-foreground" />
            <span className="ml-2 text-sm text-muted-foreground">Loading...</span>
          </div>
        ) : isError || !data ? (
          <div className="flex flex-col items-center justify-center py-10 text-muted-foreground">
            <XCircle className="h-6 w-6 mb-2 text-destructive" />
            <p className="text-sm">Failed to load where model calls go.</p>
            <Button variant="outline" size="sm" className="mt-2" onClick={() => refetch()}>
              Retry
            </Button>
          </div>
        ) : (
          <div className="space-y-3">
            <p className="text-sm text-muted-foreground">{ownServerLine(data.own_server)}</p>
            <ul className="space-y-2">
              {data.callers.map((caller) => (
                <CallerItem key={caller.key} caller={caller} />
              ))}
            </ul>
          </div>
        )}
      </CardContent>
    </Card>
  )
}
