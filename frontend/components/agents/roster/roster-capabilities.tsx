'use client'

/**
 * A card's capabilities, moved unchanged from `agent-roster.tsx`: up to five, tools first (as logos), then
 * skills, then plugins, and "+N more" for the rest.
 */
import { Badge } from '@/components/ui/badge'
import { ToolLogo } from '@/components/ui/tool-logo'
import type { PageAgent } from '../page/agent-page-types'
import { CAPABILITIES, NO_CAPABILITIES, moreCapabilities } from './roster-copy'
import { capabilityCountOf } from './roster-model'

/** How many capabilities a card shows before "+N more". */
const SHOWN = 5
const LOGO_SIZE = 24

function nameOf(record: Readonly<Record<string, unknown>>): string {
  return typeof record.name === 'string' ? record.name : ''
}

export function RosterCapabilities({ agent }: { readonly agent: PageAgent }) {
  const total = capabilityCountOf(agent)
  const tools = agent.tools.slice(0, SHOWN)
  const skills = agent.skills.slice(0, Math.max(0, SHOWN - agent.tools.length))
  const plugins = agent.plugins.slice(0, Math.max(0, SHOWN - agent.tools.length - agent.skills.length))
  return (
    <div className="mb-4">
      <p className="mb-2 text-xs text-muted-foreground">{CAPABILITIES}</p>
      <div className="flex flex-wrap items-center gap-1.5">
        {total === 0 && <span className="text-xs italic text-muted-foreground">{NO_CAPABILITIES}</span>}
        {tools.map((tool) => (
          <div key={`tool-${tool.id ?? tool.name}`} title={tool.name}>
            <ToolLogo name={tool.name} logo={tool.icon ?? undefined} size={LOGO_SIZE} showBackground
              className="border border-border/50 bg-secondary/30" />
          </div>
        ))}
        {skills.map((skill) => (
          <Badge key={`skill-${skill.id}`} variant="secondary" className="text-xs">{skill.name}</Badge>
        ))}
        {plugins.map((plugin, index) => (
          <Badge key={`plugin-${String(plugin.plugin_id ?? index)}`} variant="secondary" className="text-xs">{nameOf(plugin)}</Badge>
        ))}
        {total > SHOWN && (
          <div className="flex h-[24px] items-center justify-center rounded-md border border-border/50 bg-secondary/30 px-1.5 text-[10px] text-muted-foreground">
            {moreCapabilities(total - SHOWN)}
          </div>
        )}
      </div>
    </div>
  )
}
