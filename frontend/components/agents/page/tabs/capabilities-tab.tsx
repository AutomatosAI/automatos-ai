'use client'

/**
 * PRD-291 §4.3, §4.9a — the Capabilities tab: two lists of switches, Capabilities (the workspace's Marketplace
 * plugins, in the side column on the left) and Skills (the main column, in tiles, with a filter). Each shows what
 * the agent has first and folds the rest into a card that starts closed (PRD-315 6.4). A press waits for the
 * page's one Save, like the rest of the page (7.5). A viewer reads On or Off and can press nothing.
 */
import Link from 'next/link'

import { SKILLS_HREF } from '@/lib/agents/agent-address'

import { useAgentPage } from '../agent-page-context'
import { OpenCloseAll } from '@/components/shared/fold/settings-card'
import { useCardState } from '@/components/shared/fold/use-card-state'
import { READABLE_CLASS, TabColumns } from '@/components/shared/page/columns'
import {
  MARKETPLACE_HREF, MARKETPLACE_LINK, MORE_IN, SKILLS_LINK, SKILLS_MANAGED_ON, SWITCHES_WAIT,
} from './capabilities/capabilities-copy'
import { PluginList, SkillList } from './capabilities/capability-lists'
import { hasOthers } from './capabilities/folded-rows'
import { useCapabilities } from './capabilities/use-capabilities'

const PLUGINS_CARD = 'plugins'
const SKILLS_CARD = 'skills'
/** The two cards that open and close: each holds what the agent does not have. */
const CARDS: readonly string[] = [PLUGINS_CARD, SKILLS_CARD]
/** The name their state is kept under in this browser. */
const KEPT_AS = 'agent.capabilities'

/** Takes the tab's `AgentTabProps` and reads none of them: nothing on it polls. */
export default function CapabilitiesTab() {
  const { agentId, canEdit, refetch } = useAgentPage()
  const { plugins, skills } = useCapabilities(agentId, refetch)
  const cards = useCardState(CARDS, 'closed', KEPT_AS)

  return (
    <div className="flex flex-col gap-4" data-testid="agent-tab-capabilities">
      {(hasOthers(plugins.list) || hasOthers(skills.list)) && <OpenCloseAll cards={cards} />}
      <TabColumns
        sideAt="start"
        sideWidth="narrow"
        side={<PluginList switches={plugins} canEdit={canEdit} opening={cards.bind(PLUGINS_CARD)} />}
        main={<SkillList switches={skills} canEdit={canEdit} opening={cards.bind(SKILLS_CARD)} />}
      />
      <p className={`mt-6 text-xs text-muted-foreground ${READABLE_CLASS}`}>
        {canEdit && `${SWITCHES_WAIT} `}
        {MORE_IN} <Link href={MARKETPLACE_HREF} className="underline">{MARKETPLACE_LINK}</Link>; {SKILLS_MANAGED_ON}{' '}
        <Link href={SKILLS_HREF} className="underline">{SKILLS_LINK}</Link>.
      </p>
    </div>
  )
}
