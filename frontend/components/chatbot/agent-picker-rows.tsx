'use client'

/**
 * PRD-315 5.2 — the rows of the agent picker (agent-selector.tsx): an agent to pick with its own pin beside it, and
 * the picked agent's apps. A row's pin is a menu item of its own, so the arrow keys reach it, and pressing it keeps
 * the menu open.
 */
import type { ReactNode } from 'react'
import { Check, Pin, PinOff } from 'lucide-react'

import { agentModelName } from '@/components/agents/model-name'
import { TOUCH_TARGET } from '@/components/shared/fold/chips'
import { DropdownMenuGroup, DropdownMenuItem, DropdownMenuLabel } from '@/components/ui/dropdown-menu'
import { ToolLogo } from '@/components/ui/tool-logo'
import { cn } from '@/lib/utils'

import { AUTO_CTO_SLUG, isSessionAgent, type Agent } from './agent-types'

const ROW = cn('min-w-0 flex-1 cursor-pointer rounded-lg py-2 text-foreground', TOUCH_TARGET)
const TAG = 'shrink-0 rounded border px-1.5 py-0.5 text-[10px]'

export interface AgentPins {
  readonly isPinned: (agentId: number) => boolean
  /** Every pin is taken: an agent can be unpinned, no other can be pinned. */
  readonly full: boolean
  readonly toggle: (agentId: number) => void
}

/** What kind of partner the agent is: the platform's builder, a Claude Code session, or the model it runs on. */
function AgentTag({ agent }: { readonly agent: Agent }) {
  if (agent.slug === AUTO_CTO_SLUG) {
    return <span className={cn(TAG, 'border-success/20 bg-success/10 text-success/80')}>CTO</span>
  }
  if (isSessionAgent(agent)) {
    // PRD-239 S7 v2: picking it opens the Runtime Canvas (explorer + terminal)
    return (
      <span className={cn(TAG, 'border-primary/20 bg-primary/10 text-primary/80')} title="Opens the session in the Canvas terminal">
        Claude Code session
      </span>
    )
  }
  return (
    <span className={cn(TAG, 'border-border/30 bg-secondary/30 text-muted-foreground/70')}>
      {agentModelName(agent.agent_model_config?.model_id || agent.model_config?.model_id)}
    </span>
  )
}

interface PickRowProps {
  readonly name: string
  readonly line: string
  readonly picked: boolean
  readonly onPick: () => void
  readonly tag?: ReactNode
}

/** One partner to pick: its name, a tag, and a line about it. */
export function PickRow({ name, line, picked, onPick, tag }: PickRowProps) {
  return (
    <DropdownMenuItem role="menuitemradio" aria-checked={picked} textValue={name} onSelect={onPick} className={ROW}>
      <span className="min-w-0 flex-1">
        <span className="flex items-center gap-2">
          <span className="truncate text-sm font-medium">{name}</span>
          {tag}
        </span>
        <span className="block truncate text-xs text-muted-foreground">{line}</span>
      </span>
      {picked && <Check className="ml-2 h-4 w-4 shrink-0 text-primary" aria-hidden="true" />}
    </DropdownMenuItem>
  )
}

interface PinItemProps {
  readonly agent: Agent
  readonly pins: AgentPins
}

/** Puts the keyboard on an agent's pin once its row has been drawn in the group it moved to. */
function followPin(menu: Element | null, agentId: number): void {
  window.setTimeout(() => menu?.querySelector<HTMLElement>(`[data-agent-pin="${agentId}"]`)?.focus(), 0)
}

function PinItem({ agent, pins }: PinItemProps) {
  const pinned = pins.isPinned(agent.id)
  const Icon = pinned ? PinOff : Pin
  const name = `${pinned ? 'Unpin' : 'Pin'} ${agent.name}`
  return (
    <DropdownMenuItem
      aria-label={name}
      title={name}
      // Typing a letter jumps between agents, never to a pin.
      textValue=""
      data-agent-pin={agent.id}
      disabled={!pinned && pins.full}
      onSelect={(event) => {
        event.preventDefault()
        const menu = event.target instanceof Element ? event.target.closest('[role="menu"]') : null
        pins.toggle(agent.id)
        followPin(menu, agent.id)
      }}
      className="w-9 shrink-0 cursor-pointer justify-center px-0 text-muted-foreground [@media(pointer:coarse)]:w-11"
    >
      <Icon className="h-4 w-4" aria-hidden="true" />
    </DropdownMenuItem>
  )
}

interface AgentGroupProps {
  readonly label: string
  readonly agents: readonly Agent[]
  readonly pickedId?: number | null
  readonly onPick: (agentId: number) => void
  readonly pins: AgentPins
  /** A line under the group's name. */
  readonly note?: string
}

const GROUP_LABEL = 'px-2 text-[10px] uppercase tracking-wider text-muted-foreground'

/** A named group of agents. Nothing when it has none. */
export function AgentGroup({ label, agents, pickedId, onPick, pins, note }: AgentGroupProps) {
  if (agents.length === 0) return null
  return (
    <DropdownMenuGroup aria-label={label}>
      <DropdownMenuLabel className={GROUP_LABEL}>{label}</DropdownMenuLabel>
      {note && <p className="px-2 pb-1 text-xs text-muted-foreground">{note}</p>}
      {agents.map((agent) => (
        <div key={agent.id} role="none" className="flex items-stretch">
          <PickRow
            name={agent.name}
            line={agent.description}
            picked={pickedId === agent.id}
            onPick={() => onPick(agent.id)}
            tag={<AgentTag agent={agent} />}
          />
          <PinItem agent={agent} pins={pins} />
        </div>
      ))}
    </DropdownMenuGroup>
  )
}

interface AgentToolsProps {
  readonly agent: Agent
  /** PRD-40: asks for that tool's suggestions, drawn above the message box. */
  readonly onToolClick: (toolName: string) => void
}

/** The tools the picked agent can use. Choosing one asks for its suggestions. */
export function AgentTools({ agent, onToolClick }: AgentToolsProps) {
  const tools = agent.tools ?? []
  if (tools.length === 0) return null
  return (
    <DropdownMenuGroup aria-label={`Tools ${agent.name} can use`}>
      <DropdownMenuLabel className={GROUP_LABEL}>Tools {agent.name} can use</DropdownMenuLabel>
      <div role="none" className="flex flex-wrap gap-1 px-1 pb-1">
        {tools.map((tool) => (
          <DropdownMenuItem
            key={tool.id}
            aria-label={`Show suggestions for ${tool.name}`}
            title={`Show suggestions for ${tool.name}`}
            onSelect={() => onToolClick(tool.name)}
            className={cn('cursor-pointer gap-1.5 border border-border/60 px-2 py-1 text-xs', TOUCH_TARGET)}
          >
            <ToolLogo name={tool.name} logo={tool.icon} size={18} showBackground={false} />
            <span className="max-w-[140px] truncate">{tool.name}</span>
          </DropdownMenuItem>
        ))}
      </div>
    </DropdownMenuGroup>
  )
}
