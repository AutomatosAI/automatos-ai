'use client'

/**
 * PRD-286 Wave 2 — the body of an app's details popup. Not connected: what the Marketplace popup
 * showed, read-only (description, tool and trigger counts, sign-in methods). Both modes: the
 * Features and Triggers tabs, each with its search; a connected app's features carry the on and
 * off switches the Tools popup has always had. Saving them needs `workspace:manage`, so for anyone
 * else (or while the role is not known) the switches are read-only and Enable/Disable All is not drawn.
 */
import { useState } from 'react'
import type { ReactNode } from 'react'
import { CheckCircle, Loader2, Search, Settings, Shield, Zap } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Switch } from '@/components/ui/switch'
import type { AppTrigger } from '@/lib/tools/app-types'
import { formatAuthScheme } from './app-view'
import type { AppView } from './app-view'
import { AGENTS_CANNOT_USE_ACTION, LEGACY_SWITCHES_REVIEW, NEW_ACTIONS_START_ON } from './copy'
import type { AppActionsState } from './use-app-actions'

type DetailsTab = 'features' | 'triggers'
const ROW_CLASS = 'flex items-center justify-between p-3 rounded-lg border border-border/50 bg-secondary/10'
const BOX_CLASS = 'rounded-lg border border-border/40 bg-secondary/20 p-4'

function includes(text: string | null | undefined, query: string): boolean {
  return (text ?? '').toLowerCase().includes(query.trim().toLowerCase())
}

function triggerName(trigger: AppTrigger): string {
  if (typeof trigger === 'string') return trigger || 'Trigger'
  return trigger.display_name || trigger.name || trigger.trigger_name || 'Trigger'
}

function triggerDescription(trigger: AppTrigger): string | undefined {
  return typeof trigger === 'string' ? undefined : trigger.description
}

export function AppOverview({ app }: { app: AppView }) {
  return (
    <div className="space-y-6">
      <div className="space-y-3">
        <h3 className="text-sm font-semibold flex items-center gap-2"><Settings className="w-4 h-4" />Description</h3>
        <div className={BOX_CLASS}><p className="text-sm text-muted-foreground leading-relaxed">{app.description}</p></div>
      </div>
      {!app.connected && (
        <div className="grid grid-cols-2 gap-4">
          <div className={BOX_CLASS}>
            <div className="text-2xl font-bold text-[hsl(var(--info))]">{app.actionCount}</div>
            <div className="text-sm text-muted-foreground">Features Available</div>
          </div>
          <div className={BOX_CLASS}>
            <div className="text-2xl font-bold text-[hsl(var(--agent))]">{app.triggerCount}</div>
            <div className="text-sm text-muted-foreground">Triggers Available</div>
          </div>
        </div>
      )}
      {!app.connected && app.authSchemes.length > 0 && (
        <div className="space-y-3">
          <h3 className="text-sm font-semibold flex items-center gap-2"><Shield className="w-4 h-4" />Authentication Methods</h3>
          <div className="flex flex-wrap gap-2">
            {app.authSchemes.map((scheme) => (
              <Badge key={scheme} variant="outline" className="text-xs border-primary/40 text-primary">{formatAuthScheme(scheme)}</Badge>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

function ListSearch({ placeholder, value, onChange }: { placeholder: string; value: string; onChange: (v: string) => void }) {
  return (
    <div className="relative flex-1">
      <Search className="pointer-events-none z-10 absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-muted-foreground" />
      <Input placeholder={placeholder} value={value} onChange={(e) => onChange(e.target.value)} className="pl-9" />
    </div>
  )
}

interface FeatureListProps {
  readonly connected: boolean
  /** May change the switches: connected, and this person may manage the workspace. */
  readonly editable: boolean
  readonly state: AppActionsState
}

function FeatureList({ connected, editable, state }: FeatureListProps) {
  const [query, setQuery] = useState('')
  const shown = state.actions.filter((a) => includes(a.name, query) || includes(a.display_name, query))
  const allOn = state.actions.length > 0 && state.actions.every((a) => a.enabled)
  return (
    <div className="flex flex-col">
      {connected && state.legacySwitchesUnreviewed && (
        <p data-testid="legacy-switches-review" role="status" className="mb-3 rounded-lg border border-warning/40 bg-warning/10 p-3 text-sm text-warning">
          {LEGACY_SWITCHES_REVIEW}
        </p>
      )}
      {connected && (
        <p className="mb-3 text-xs text-muted-foreground">{NEW_ACTIONS_START_ON}</p>
      )}
      <div className="flex items-center gap-4 mb-4">
        <ListSearch placeholder="Search features..." value={query} onChange={setQuery} />
        {editable && state.actions.length > 0 && (
          <Button size="sm" variant="outline" className="shrink-0 text-xs" onClick={() => state.setAll(!allOn)}>
            {allOn ? 'Disable All' : 'Enable All'}
          </Button>
        )}
      </div>
      <div className="space-y-2 mb-4 max-h-96 overflow-y-auto">
        {state.loading && <div className="flex justify-center p-8"><Loader2 className="w-6 h-6 animate-spin text-muted-foreground" /></div>}
        {!state.loading && shown.length === 0 && <div className="text-center p-8 text-muted-foreground">No features found.</div>}
        {!state.loading && shown.map((action) => (
          <div key={action.name} className={ROW_CLASS} data-testid="app-feature">
            <div className="min-w-0 mr-4">
              <div className="font-medium text-sm flex items-center gap-2">
                {!connected && <CheckCircle className="w-3 h-3 text-[hsl(var(--info))] shrink-0" />}
                {action.display_name || action.name}
              </div>
              {action.description && <div className="text-xs text-muted-foreground truncate">{action.description}</div>}
              {connected && !action.enabled && (
                <div className="text-xs text-muted-foreground mt-0.5">{AGENTS_CANNOT_USE_ACTION}</div>
              )}
            </div>
            {connected && (
              <Switch
                checked={action.enabled}
                disabled={!editable}
                onCheckedChange={() => state.toggle(action.name)}
                aria-label={action.display_name || action.name}
              />
            )}
          </div>
        ))}
      </div>
    </div>
  )
}

function TriggerList({ triggers }: { triggers: readonly AppTrigger[] }) {
  const [query, setQuery] = useState('')
  const shown = triggers.filter((t) => includes(triggerName(t), query))
  return (
    <div className="flex flex-col">
      <div className="flex items-center gap-4 mb-4">
        <ListSearch placeholder="Search triggers..." value={query} onChange={setQuery} />
      </div>
      <div className="space-y-2 max-h-96 overflow-y-auto">
        {shown.length === 0 && <div className="text-center p-8 text-muted-foreground">No triggers available.</div>}
        {shown.map((trigger, index) => (
          <div key={`${index}-${triggerName(trigger)}`} className={ROW_CLASS} data-testid="app-trigger">
            <div className="min-w-0 mr-4">
              <div className="font-medium text-sm flex items-center gap-2">
                <Zap className="w-3 h-3 text-[hsl(var(--agent))] shrink-0" />
                {triggerName(trigger)}
              </div>
              {triggerDescription(trigger) && <div className="text-xs text-muted-foreground truncate">{triggerDescription(trigger)}</div>}
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

function TabButton({ on, onClick, children }: { on: boolean; onClick: () => void; children: ReactNode }) {
  const tone = on ? 'border-primary text-primary' : 'border-transparent text-muted-foreground hover:text-foreground'
  return (
    <button type="button" role="tab" aria-selected={on} onClick={onClick} className={`text-sm font-medium pb-2 border-b-2 transition-colors ${tone}`}>
      {children}
    </button>
  )
}

interface AppFeatureTabsProps {
  readonly app: AppView
  readonly state: AppActionsState
  readonly tab: DetailsTab
  readonly onTab: (tab: DetailsTab) => void
  /** May change a connected app's switches. */
  readonly editable: boolean
}

export function AppFeatureTabs({ app, state, tab, onTab, editable }: AppFeatureTabsProps) {
  return (
    <div className="space-y-4">
      <div className="flex space-x-4 border-b border-border/40" role="tablist">
        <TabButton on={tab === 'features'} onClick={() => onTab('features')}>Features ({state.actions.length})</TabButton>
        <TabButton on={tab === 'triggers'} onClick={() => onTab('triggers')}>Triggers ({app.triggers.length})</TabButton>
      </div>
      {tab === 'features' ? <FeatureList connected={app.connected} editable={app.connected && editable} state={state} /> : <TriggerList triggers={app.triggers} />}
    </div>
  )
}

export type { DetailsTab }
