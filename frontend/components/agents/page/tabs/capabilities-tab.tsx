'use client'

/**
 * PRD-291 §4.3 — the Capabilities tab: two lists of switches, Capabilities (the workspace's Marketplace
 * plugins) and Skills. Each switch saves at once through the Configure popup's routes and says "Saved"
 * beside the one that changed; it registers no draft part. A viewer reads On or Off and can press nothing.
 */
import Link from 'next/link'

import { SKILLS_HREF } from '@/lib/agents/agent-address'

import { useAgentPage } from '../agent-page-context'
import {
  MARKETPLACE_HREF, MARKETPLACE_LINK, MORE_IN, SAVES_AT_ONCE, SKILLS_LINK, SKILLS_MANAGED_ON,
} from './capabilities/capabilities-copy'
import { PluginList, SkillList } from './capabilities/capability-lists'
import { useCapabilities } from './capabilities/use-capabilities'

/** Takes the tab's `AgentTabProps` and reads none of them: nothing on it polls. */
export default function CapabilitiesTab() {
  const { agentId, canEdit, refetch } = useAgentPage()
  const { plugins, skills } = useCapabilities(agentId, refetch)

  return (
    <div className="flex max-w-[720px] flex-col gap-10" data-testid="agent-tab-capabilities">
      <PluginList switches={plugins} canEdit={canEdit} />
      <SkillList switches={skills} canEdit={canEdit} />
      <p className="text-xs text-muted-foreground">
        {canEdit && `${SAVES_AT_ONCE} `}
        {MORE_IN} <Link href={MARKETPLACE_HREF} className="underline">{MARKETPLACE_LINK}</Link>; {SKILLS_MANAGED_ON}{' '}
        <Link href={SKILLS_HREF} className="underline">{SKILLS_LINK}</Link>.
      </p>
    </div>
  )
}
