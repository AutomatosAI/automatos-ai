/**
 * One Marketplace page for everyone (PRD-270 §5.7) — the public reads of Plugins and Skills
 * in the shapes the member tabs' own cards draw (PluginCard, SkillGridCard).
 * (PRD-286 W2: Applications left the Marketplace for Tools & Integrations. PRD-287 D4: LLMs left it
 * for Settings → Models.)
 *
 * Only what the public item says is mapped: its display fields (checked by `publicItem`) and the
 * type's plain facts from the raw answer (a plugin's version and counts, a skill's version). What
 * the member shape wants and the public read doesn't carry is left empty, never made up: no token
 * estimates. Counts of use (a plugin's enables) are 0 here and the cards don't show them signed out
 * (useMarketplaceAccess); a 0 token estimate is one the skill cards already hide.
 */
import { countOf } from '@/lib/marketplace/source/public-reads'
import type { PublicEntry } from '@/lib/marketplace/source/public-reads'

import type { PluginSummary } from '../plugin-types'
import type { Skill } from '../marketplace-skills-tab'

const NOT_RECORDED = ''

function textOf(value: unknown): string | null {
  return typeof value === 'string' && value.trim() ? value.trim() : null
}

/** A plugin as the Capabilities › Plugins cards draw it. */
export function pluginOf({ item, raw }: PublicEntry): PluginSummary {
  return {
    id: item.key,
    slug: item.key,
    name: item.name,
    version: textOf(raw.version) ?? NOT_RECORDED,
    description: item.description,
    category_id: null,
    category_name: item.category,
    tags: [...item.tags],
    skills_count: countOf(raw.skillsCount),
    commands_count: countOf(raw.commandsCount),
    agents_count: countOf(raw.agentsCount),
    hooks_count: countOf(raw.hooksCount),
    token_estimate: 0,
    enable_count: 0,
    is_featured: false,
    security_status: null,
    approval_status: null,
    original_author: item.publisher || null,
    license: null,
    created_at: null,
  }
}

/** A skill as the Capabilities › Skills cards draw it; `id` is its place in the list (cards never show it). */
export function skillOf({ item, raw }: PublicEntry, index: number): Skill {
  return {
    id: index,
    name: item.name,
    description: item.description,
    category: item.category,
    skill_version: textOf(raw.version),
    tags: [...item.tags],
    estimated_tokens: 0,
    skill_source: null,
    is_enabled: false,
  }
}
