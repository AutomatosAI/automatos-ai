'use client'

/**
 * A card's capabilities on one row: up to three, tools first (as logos), then skills, then plugins, and
 * "+N more" for the rest, which names them on hover. An agent with none draws nothing (PRD-315 4.14).
 */
import { Badge } from '@/components/ui/badge'
import { ToolLogo } from '@/components/ui/tool-logo'
import type { PageAgent } from '../page/agent-page-types'
import { moreCapabilities } from './roster-copy'

/** How many capabilities a card shows before "+N more". */
const SHOWN = 3
const LOGO_SIZE = 24

interface Capability {
  readonly key: string
  readonly name: string
  /** A tool is drawn as its logo; a skill or a plugin by its name. */
  readonly tool: boolean
  readonly logo?: string
}

function nameOf(record: Readonly<Record<string, unknown>>): string {
  return typeof record.name === 'string' ? record.name : ''
}

function capabilitiesOf(agent: PageAgent): Capability[] {
  return [
    ...agent.tools.map((tool) => ({ key: `tool-${tool.id ?? tool.name}`, name: tool.name, tool: true, logo: tool.icon ?? undefined })),
    ...agent.skills.map((skill) => ({ key: `skill-${skill.id}`, name: skill.name, tool: false })),
    ...agent.plugins.map((plugin, index) => ({ key: `plugin-${String(plugin.plugin_id ?? index)}`, name: nameOf(plugin), tool: false })),
  ]
}

function CapabilityMark({ capability }: { readonly capability: Capability }) {
  if (capability.tool) {
    return (
      <div className="shrink-0" title={capability.name}>
        <ToolLogo name={capability.name} logo={capability.logo} size={LOGO_SIZE} showBackground
          className="border border-border/50 bg-secondary/30" />
      </div>
    )
  }
  return (
    <Badge variant="secondary" className="min-w-0 text-xs" title={capability.name}>
      <span className="truncate">{capability.name}</span>
    </Badge>
  )
}

export function RosterCapabilities({ agent }: { readonly agent: PageAgent }) {
  const capabilities = capabilitiesOf(agent)
  if (capabilities.length === 0) return null
  const rest = capabilities.slice(SHOWN)
  return (
    <div className="flex min-w-0 items-center gap-1.5" data-testid="roster-capabilities">
      {capabilities.slice(0, SHOWN).map((capability) => <CapabilityMark key={capability.key} capability={capability} />)}
      {rest.length > 0 && (
        <span
          className="flex h-[24px] shrink-0 items-center whitespace-nowrap rounded-md border border-border/50 bg-secondary/30 px-1.5 text-[10px] text-muted-foreground"
          title={rest.map((capability) => capability.name).filter(Boolean).join(', ')}
        >
          {moreCapabilities(rest.length)}
        </span>
      )}
    </div>
  )
}
