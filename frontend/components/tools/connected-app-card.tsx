'use client'

/**
 * PRD-286 Wave 2 — a card under Your apps: a connected app, with View and Manage as before (both
 * open its details popup, where its tools are switched on and off and it is disconnected). The
 * card itself opens the popup too. Moved from tools-dashboard.tsx's ToolCard, connected branch.
 */
import type { MouseEvent } from 'react'
import { motion } from 'framer-motion'
import { Settings, Wrench, Zap } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent } from '@/components/ui/card'
import { ToolLogo } from '@/components/ui/tool-logo'
import type { ViewMode } from '@/hooks/use-view-mode'
import { firstCategory } from './app-view'
import type { AppView } from './app-view'
import { usedByAgentsLine } from './copy'

const LIST_DELAY_S = 0.03
const GRID_DELAY_S = 0.1
const MANAGE_CLASS = 'text-[hsl(var(--info))] border border-[hsl(var(--info))]/30'

interface ConnectedAppCardProps {
  readonly app: AppView
  readonly viewMode: ViewMode
  readonly index: number
  readonly onOpen: (app: AppView) => void
}

function stopThen(open: () => void) {
  return (event: MouseEvent) => {
    event.stopPropagation()
    open()
  }
}

/** "12 Tools | 3 Triggers". */
export function AppCounts({ app }: { app: AppView }) {
  return (
    <div className="flex items-center gap-4 text-xs text-muted-foreground mt-4">
      <div className="flex items-center gap-1">
        <Wrench className="w-3 h-3" />
        <span>{app.actionCount} Tools</span>
      </div>
      <span className="text-border">|</span>
      <div className="flex items-center gap-1">
        <Zap className="w-3 h-3" />
        <span>{app.triggerCount} Triggers</span>
      </div>
    </div>
  )
}

function ConnectedListCard({ app, onOpen }: { app: AppView; onOpen: () => void }) {
  const agentNames = app.agents.map((a) => a.name)
  const agentsLine = usedByAgentsLine(agentNames)
  return (
    <Card className="glass-card hover:border-primary/20 transition-all h-full cursor-pointer" onClick={onOpen}>
      <CardContent className="p-3 flex items-center gap-3 h-full">
        <ToolLogo logo={app.logo} name={app.displayName} size={36} showBackground={true} />
        <div className="flex-1 min-w-0">
          <h3 className="font-semibold text-sm truncate">{app.displayName}</h3>
          <p className="text-xs text-muted-foreground truncate">{firstCategory(app)}</p>
          <p
            data-testid="connected-app-agents"
            title={agentNames.join(', ') || undefined}
            className="text-[11px] text-muted-foreground truncate"
          >
            {agentsLine}
          </p>
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          <Button variant="outline" size="sm" onClick={stopThen(onOpen)} className="h-7 text-xs px-2">
            View
          </Button>
          <Button size="sm" variant="ghost" className={`h-7 text-xs px-2 ${MANAGE_CLASS} hover:bg-[hsl(var(--info))]/10`} onClick={stopThen(onOpen)}>
            <Settings className="w-3 h-3 mr-1" />
            Manage
          </Button>
        </div>
      </CardContent>
    </Card>
  )
}

function ConnectedGridCard({ app, onOpen }: { app: AppView; onOpen: () => void }) {
  const agentNames = app.agents.map((a) => a.name)
  const agentsLine = usedByAgentsLine(agentNames)
  return (
    <Card
      className="glass-card card-glow transition-all duration-300 flex flex-col h-full group cursor-pointer border-[hsl(var(--success))]/30 hover:border-[hsl(var(--success))]/50"
      onClick={onOpen}
    >
      <CardContent className="p-5 flex flex-col flex-1">
        <div className="flex items-center gap-3">
          <ToolLogo logo={app.logo} name={app.displayName} size={40} showBackground={true} />
          <div className="min-w-0 flex-1">
            <h3 className="font-semibold text-sm leading-tight line-clamp-2 break-words">{app.displayName}</h3>
            <Badge variant="outline" className="mt-1 capitalize text-[10px] h-5">{firstCategory(app)}</Badge>
          </div>
          <Badge className="bg-[hsl(var(--success))]/20 text-[hsl(var(--success))] border-none text-xs px-2 py-0.5 shrink-0">
            Connected
          </Badge>
        </div>
        <AppCounts app={app} />
        <p
          data-testid="connected-app-agents"
          title={agentNames.join(', ') || undefined}
          className="mt-2 text-xs text-muted-foreground truncate"
        >
          {agentsLine}
        </p>
        <div className="flex items-center gap-2 pt-4 mt-auto">
          <Button variant="outline" size="sm" onClick={stopThen(onOpen)} className="flex-1 h-8">
            View
          </Button>
          <Button size="sm" variant="secondary" className={`flex-1 h-8 bg-[hsl(var(--info))]/10 ${MANAGE_CLASS} hover:bg-[hsl(var(--info))]/20`} onClick={stopThen(onOpen)}>
            <Settings className="w-3 h-3 mr-1.5" />
            Manage
          </Button>
        </div>
      </CardContent>
    </Card>
  )
}

export function ConnectedAppCard({ app, viewMode, index, onOpen }: ConnectedAppCardProps) {
  const open = () => onOpen(app)
  const list = viewMode === 'list'
  return (
    <motion.div
      data-testid="connected-app-card"
      data-app={app.name}
      initial={{ opacity: 0, y: list ? 10 : 20 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: list ? 10 : 20 }}
      transition={{ delay: index * (list ? LIST_DELAY_S : GRID_DELAY_S) }}
    >
      {list ? <ConnectedListCard app={app} onOpen={open} /> : <ConnectedGridCard app={app} onOpen={open} />}
    </motion.div>
  )
}
