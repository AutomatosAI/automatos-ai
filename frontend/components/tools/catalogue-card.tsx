'use client'

/**
 * PRD-286 Wave 2 — a card for an app that is not connected: in All apps, and under Needs connecting
 * with the agents that need it. Logo, name, first category, tool and trigger counts, how the app
 * signs in, and Connect (or who may connect). The card opens the app's details popup; its Connect
 * button connects at once instead. Moved from the Marketplace Applications tab's cards.
 *
 * PRD-286 W5: an app whose sign-in expired (Needs connecting) has Reconnect, the same connect.
 */
import type { ReactNode } from 'react'
import { motion } from 'framer-motion'

import { Badge } from '@/components/ui/badge'
import { Card, CardContent } from '@/components/ui/card'
import { ToolLogo } from '@/components/ui/tool-logo'
import type { ViewMode } from '@/hooks/use-view-mode'
import { firstCategory, formatAuthScheme } from './app-view'
import type { AppView } from './app-view'
import { AppCounts } from './connected-app-card'
import { ConnectControl } from './connect-control'
import type { ConnectPermission } from './use-tools-connect'

const LIST_DELAY_S = 0.03
const GRID_DELAY_S = 0.05
/** The card shows at most this many sign-in methods; the popup lists them all. */
const SHOWN_AUTH_SCHEMES = 2

export interface CatalogueCardProps {
  readonly app: AppView
  readonly viewMode: ViewMode
  readonly index: number
  readonly permission: ConnectPermission
  /** The app being connected, if any. */
  readonly connecting: string | null
  readonly onConnect: (app: AppView) => void
  readonly onOpen: (app: AppView) => void
  /** A line under the name, such as the agents that need it. */
  readonly note?: string
}

function AuthSchemes({ app }: { app: AppView }) {
  if (app.authSchemes.length === 0) return null
  return (
    <div className="flex flex-wrap gap-2 mt-3">
      {app.authSchemes.slice(0, SHOWN_AUTH_SCHEMES).map((scheme) => (
        <Badge key={scheme} variant="outline" className="text-[10px] h-5 border-primary/30 text-primary">
          {formatAuthScheme(scheme)}
        </Badge>
      ))}
    </div>
  )
}

function CardBody({ app, viewMode, note, control }: { app: AppView; viewMode: ViewMode; note?: string; control: ReactNode }) {
  if (viewMode === 'list') {
    return (
      <CardContent className="p-3 flex items-center gap-3 h-full">
        <ToolLogo logo={app.logo} name={app.displayName} size={36} showBackground={true} />
        <div className="flex-1 min-w-0">
          <div className="flex items-center gap-2">
            <span className="font-semibold text-sm truncate">{app.displayName}</span>
            <Badge variant="outline" className="text-[10px] h-5 shrink-0">{firstCategory(app)}</Badge>
          </div>
          <p className="text-xs text-muted-foreground mt-0.5 truncate">
            {note || `${app.actionCount} Tools · ${app.triggerCount} Triggers`}
          </p>
        </div>
        <div className="shrink-0">{control}</div>
      </CardContent>
    )
  }
  return (
    <CardContent className="p-5 flex flex-col flex-1">
      <div className="flex items-center gap-3">
        <ToolLogo logo={app.logo} name={app.displayName} size={40} showBackground={true} />
        <div className="min-w-0 flex-1">
          <h3 className="font-semibold text-sm leading-tight truncate">{app.displayName}</h3>
          <Badge variant="outline" className="mt-1 capitalize text-[10px] h-5">{firstCategory(app)}</Badge>
        </div>
      </div>
      {note && <p className="text-xs text-muted-foreground mt-3">{note}</p>}
      <AppCounts app={app} />
      <AuthSchemes app={app} />
      <div className="flex items-center pt-4 mt-auto">{control}</div>
    </CardContent>
  )
}

export function CatalogueCard({ app, viewMode, index, permission, connecting, onConnect, onOpen, note }: CatalogueCardProps) {
  const list = viewMode === 'list'
  const control = (
    <ConnectControl
      label={app.displayName}
      permission={permission}
      connecting={connecting === app.name}
      busy={connecting !== null}
      onConnect={() => onConnect(app)}
      className={list ? 'h-7 text-xs px-2' : 'flex-1 h-8'}
      reconnect={app.expired === true}
    />
  )
  return (
    <motion.div
      data-testid="catalogue-app-card"
      data-app={app.name}
      data-expired={app.expired === true ? 'true' : undefined}
      initial={{ opacity: 0, y: list ? 10 : 20 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: list ? 10 : 20 }}
      transition={{ delay: (index % 12) * (list ? LIST_DELAY_S : GRID_DELAY_S) }}
    >
      <Card
        className={`glass-card ${list ? '' : 'card-glow flex flex-col'} hover:border-primary/20 transition-all h-full cursor-pointer`}
        onClick={() => onOpen(app)}
      >
        <CardBody app={app} viewMode={viewMode} note={note} control={control} />
      </Card>
    </motion.div>
  )
}
