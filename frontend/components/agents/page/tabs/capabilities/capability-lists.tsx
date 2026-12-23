'use client'

/**
 * PRD-291 §4.3 — the Capabilities list and the Skills list, each row as the Configure popup drew it. Each shows
 * what the agent has first and folds the rest (PRD-315 6.4); a press waits for the page's Save (7.5).
 */
import Link from 'next/link'
import { ExternalLink, Sparkles, Terminal, Zap } from 'lucide-react'
import { useState } from 'react'

import type { CardOpening } from '@/components/shared/fold/use-card-state'
import {
  BROWSE_MARKETPLACE, EMPTY_PLUGINS_TEXT, EMPTY_PLUGINS_TITLE, EMPTY_SKILLS_HINT, EMPTY_SKILLS_TEXT,
  MARKETPLACE_HREF, NO_PLUGIN_ON, NO_SKILL_MATCHES, NO_SKILL_ON, OTHER_PLUGINS_TITLE, OTHER_SKILLS_TITLE,
  PLUGINS_FAILED, PLUGINS_LEAD, PLUGINS_TITLE, SKILLS_FAILED, SKILLS_LEAD, SKILLS_TITLE, filteredSkillCount,
  pluginMeta, tokenEstimate,
} from './capabilities-copy'
import { filterRows, isFiltering } from './capabilities-model'
import type { WorkspacePlugin, WorkspaceSkill } from './capabilities-model'
import type { RowsLook } from './folded-rows'
import { SkillFilter } from './skill-filter'
import { SwitchRow } from './switch-row'
import { SwitchSection } from './switch-section'
import type { SwitchSectionFilter } from './switch-section'
import type { SwitchList } from './use-switch-list'

interface ListProps<R, K> {
  readonly switches: SwitchList<R, K>
  readonly canEdit: boolean
  /** Whether the card with the rows the agent does not have is open. */
  readonly opening: CardOpening
}

/** The side column: one divided list, a few rows of it. */
const PLUGIN_ROWS: RowsLook = {
  tiles: false, firstOn: 6, firstOthers: 12, noneOn: NO_PLUGIN_ON, othersTitle: OTHER_PLUGINS_TITLE, othersTestId: 'other-capabilities',
}
/** The main column: tiles, in whole rows of two, three or four. */
const SKILL_ROWS: RowsLook = {
  tiles: true, firstOn: 12, firstOthers: 24, noneOn: NO_SKILL_ON, othersTitle: OTHER_SKILLS_TITLE, othersTestId: 'other-skills',
}

function NoPlugins() {
  return (
    <div className="flex flex-col items-center gap-3 py-8 text-center" data-testid="capabilities-empty">
      <Sparkles className="h-12 w-12 text-muted-foreground" aria-hidden="true" />
      <h3 className="text-lg font-semibold text-foreground">{EMPTY_PLUGINS_TITLE}</h3>
      <p className="text-sm text-muted-foreground">{EMPTY_PLUGINS_TEXT}</p>
      <Link href={MARKETPLACE_HREF} className="inline-flex items-center gap-2 rounded-lg border border-border px-3 py-1.5 text-sm text-foreground">
        <ExternalLink className="h-4 w-4" aria-hidden="true" />
        {BROWSE_MARKETPLACE}
      </Link>
    </div>
  )
}

function NoSkills() {
  return (
    <div className="flex flex-col items-center gap-1 py-6 text-center" data-testid="skills-empty">
      <Zap className="mb-2 h-10 w-10 text-muted-foreground" aria-hidden="true" />
      <p className="text-sm text-muted-foreground">{EMPTY_SKILLS_TEXT}</p>
      <p className="text-xs text-muted-foreground">{EMPTY_SKILLS_HINT}</p>
    </div>
  )
}

export function PluginList({ switches, canEdit, opening }: ListProps<WorkspacePlugin, string>) {
  return (
    <SwitchSection
      title={PLUGINS_TITLE} lead={PLUGINS_LEAD} switches={switches} countTestId="capability-count"
      failedText={PLUGINS_FAILED} empty={<NoPlugins />} look={PLUGIN_ROWS} opening={opening}
    >
      {(plugin, { on, unsaved }) => (
        <SwitchRow
          key={plugin.id} rowId={`plugin-${plugin.id}`} name={plugin.name} version={plugin.version}
          verified={plugin.verified} category={plugin.category} description={plugin.description}
          meta={pluginMeta(plugin.skillsCount, plugin.commandsCount, plugin.tokens)}
          on={on} unsaved={unsaved} canEdit={canEdit} onToggle={() => switches.toggle(plugin.id)}
        />
      )}
    </SwitchSection>
  )
}

function skillMeta(skill: WorkspaceSkill) {
  return (
    <span className="flex items-center gap-4">
      {skill.tokens > 0 && <span>{tokenEstimate(skill.tokens)}</span>}
      {skill.source && (
        <span className="flex items-center gap-1"><Terminal className="h-3 w-3" aria-hidden="true" />{skill.source}</span>
      )}
    </span>
  )
}

export function SkillList({ switches, canEdit, opening }: ListProps<WorkspaceSkill, number>) {
  const [text, setText] = useState('')
  const [onOnly, setOnOnly] = useState(false)
  // View state only (D31): never saved, never in the page's draft, never changes which skills are on.
  const filter: SwitchSectionFilter<WorkspaceSkill, number> = {
    rows: (rows, on) => filterRows(rows, on, text, onOnly),
    active: isFiltering(text, onOnly),
    count: filteredSkillCount,
    toolbar: <SkillFilter text={text} onOnly={onOnly} onText={setText} onOnlyChange={setOnOnly} />,
    noMatch: NO_SKILL_MATCHES,
  }
  return (
    <SwitchSection
      title={SKILLS_TITLE} lead={SKILLS_LEAD} switches={switches} filter={filter} countTestId="skill-count"
      failedText={SKILLS_FAILED} empty={<NoSkills />} look={SKILL_ROWS} opening={opening}
    >
      {(skill, { on, unsaved }) => (
        <SwitchRow
          key={skill.id} rowId={`skill-${skill.id}`} name={skill.name} version={skill.version} tile
          category={skill.category} description={skill.description} meta={skillMeta(skill)}
          on={on} unsaved={unsaved} canEdit={canEdit} onToggle={() => switches.toggle(skill.id)}
        />
      )}
    </SwitchSection>
  )
}
