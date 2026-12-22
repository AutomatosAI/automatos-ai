'use client'

/** PRD-291 §4.3 — the Capabilities list and the Skills list, each row as the Configure popup drew it. */
import Link from 'next/link'
import { ExternalLink, Sparkles, Terminal, Zap } from 'lucide-react'
import { useState } from 'react'

import {
  BROWSE_MARKETPLACE, EMPTY_PLUGINS_TEXT, EMPTY_PLUGINS_TITLE, EMPTY_SKILLS_HINT, EMPTY_SKILLS_TEXT,
  MARKETPLACE_HREF, NO_SKILL_MATCHES, PLUGINS_FAILED, PLUGINS_LEAD, PLUGINS_TITLE, SKILLS_FAILED, SKILLS_LEAD,
  SKILLS_TITLE, filteredSkillCount, pluginCount, pluginMeta, skillCount, tokenEstimate,
} from './capabilities-copy'
import { assignedTokens, filterRows, isFiltering } from './capabilities-model'
import type { WorkspacePlugin, WorkspaceSkill } from './capabilities-model'
import { SkillFilter } from './skill-filter'
import { SwitchRow } from './switch-row'
import { SwitchSection } from './switch-section'
import type { SwitchSectionView } from './switch-section'
import type { SwitchList } from './use-switch-list'

interface ListProps<R, K> {
  readonly switches: SwitchList<R, K>
  readonly canEdit: boolean
}

function savedOf<R, K>(switches: SwitchList<R, K>, id: K): boolean | null {
  const { outcome } = switches
  return outcome !== null && outcome.id === id ? outcome.saved : null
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

export function PluginList({ switches, canEdit }: ListProps<WorkspacePlugin, string>) {
  return (
    <SwitchSection
      title={PLUGINS_TITLE} lead={PLUGINS_LEAD} list={switches.list} count={pluginCount} countTestId="capability-count"
      tokens={assignedTokens} failedText={PLUGINS_FAILED} empty={<NoPlugins />} onRetry={switches.retry}
    >
      {(rows, on) => rows.map((plugin) => (
        <SwitchRow
          key={plugin.id} rowId={`plugin-${plugin.id}`} name={plugin.name} version={plugin.version}
          verified={plugin.verified} category={plugin.category} description={plugin.description}
          meta={pluginMeta(plugin.skillsCount, plugin.commandsCount, plugin.tokens)}
          on={on.has(plugin.id)} saved={savedOf(switches, plugin.id)} canEdit={canEdit}
          disabled={switches.saving} onToggle={() => { void switches.toggle(plugin.id) }}
        />
      ))}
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

const NO_HELD: ReadonlySet<number> = new Set<number>()

export function SkillList({ switches, canEdit }: ListProps<WorkspaceSkill, number>) {
  const [text, setText] = useState('')
  const [onOnly, setOnOnly] = useState(false)
  // Skills toggled while "On only" is active stay shown until the filter changes (text, or On only turned off).
  const [held, setHeld] = useState<ReadonlySet<number>>(NO_HELD)
  // View state only (D31): never saved, never in the page's draft, never changes which skills are on.
  const view: SwitchSectionView<WorkspaceSkill, number> = {
    rows: (rows, on) => filterRows(rows, on, text, onOnly, held),
    active: isFiltering(text, onOnly),
    count: filteredSkillCount,
    toolbar: (
      <SkillFilter
        text={text} onOnly={onOnly}
        onText={(next) => { setText(next); setHeld(NO_HELD) }}
        onOnlyChange={(next) => { setOnOnly(next); setHeld(NO_HELD) }}
      />
    ),
    noMatch: NO_SKILL_MATCHES,
  }
  const toggle = (id: number) => {
    if (onOnly) setHeld((current) => new Set(current).add(id))
    void switches.toggle(id)
  }
  return (
    <SwitchSection
      title={SKILLS_TITLE} lead={SKILLS_LEAD} list={switches.list} count={skillCount} view={view} countTestId="skill-count"
      tokens={assignedTokens} failedText={SKILLS_FAILED} empty={<NoSkills />} onRetry={switches.retry}
    >
      {(rows, on) => rows.map((skill) => (
        <SwitchRow
          key={skill.id} rowId={`skill-${skill.id}`} name={skill.name} version={skill.version} tile
          category={skill.category} description={skill.description} meta={skillMeta(skill)}
          on={on.has(skill.id)} saved={savedOf(switches, skill.id)} canEdit={canEdit}
          disabled={switches.saving} onToggle={() => toggle(skill.id)}
        />
      ))}
    </SwitchSection>
  )
}
