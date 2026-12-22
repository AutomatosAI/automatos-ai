/**
 * PRD-293 US-410 — the words of Settings → Icons, and what it offers: the icon styles and the four groups of
 * places an operator can give an icon to. Each place's id is the key it is stored under in
 * `system_icon_mappings`, which the sidebar, the agent, skill and Playbook screens read.
 */

export interface IconPlace {
  /** The key in `system_icon_mappings`. */
  readonly id: string
  readonly label: string
}

export interface IconGroup {
  /** The card's id, and its area in the section's draft. */
  readonly id: string
  readonly title: string
  readonly description: string
  /** Open when the section opens. */
  readonly startsOpen: boolean
  readonly places: readonly IconPlace[]
}

export interface IconStyle {
  /** The value stored as `active_icon_style`. */
  readonly id: string
  readonly label: string
  readonly description: string
  /** Icons drawn in this style on its tile. */
  readonly preview: readonly string[]
}

const LINE_PREVIEW = ['brain', 'cog', 'graph'] as const

function lineStyle(colour: string): IconStyle {
  return {
    id: `core-line-${colour.toLowerCase()}`,
    label: `Core Line, ${colour}`,
    description: `Line icons in ${colour.toLowerCase()}.`,
    preview: LINE_PREVIEW,
  }
}

export const ICON_STYLES: readonly IconStyle[] = [
  { id: 'default', label: 'Core Gradient', description: 'Icons in several colours, with a gradient.', preview: ['atom', 'view-setting-gear', 'graph'] },
  ...['Orange', 'Blue', 'Green', 'Red', 'Yellow', 'Purple'].map(lineStyle),
]

export const ICON_GROUPS: readonly IconGroup[] = [
  {
    id: 'sidebar', title: 'Sidebar', description: 'The icons of the main menu.', startsOpen: true,
    places: [
      { id: 'nav_chat', label: 'Chat' }, { id: 'nav_activity', label: 'Command Center' },
      { id: 'nav_dashboards', label: 'Dashboards' },
      { id: 'nav_agents', label: 'Agents' }, { id: 'nav_tools', label: 'Tools & Integrations' },
      { id: 'nav_marketplace', label: 'Marketplace' }, { id: 'nav_knowledge', label: 'Knowledge Base' },
      { id: 'nav_team', label: 'Team' }, { id: 'nav_context', label: 'Context Engineering' },
      { id: 'nav_dashboard', label: 'Dashboard' }, { id: 'nav_analytics', label: 'Analytics' },
      { id: 'nav_settings', label: 'Settings' },
    ],
  },
  {
    id: 'entities', title: 'Platform things', startsOpen: true,
    description: 'The icon of each kind of thing, on its numbers, its cards and its empty lists.',
    places: [
      { id: 'global_agent', label: 'Agents' }, { id: 'global_document', label: 'Documents' },
      { id: 'global_tool', label: 'Tools' }, { id: 'global_skill', label: 'Skills' },
      { id: 'global_plugin', label: 'Plugins and widgets' }, { id: 'global_recipe', label: 'Playbooks' },
      { id: 'global_workflow', label: 'Missions' }, { id: 'global_store', label: 'Marketplace' },
      { id: 'global_analytics', label: 'Analytics' }, { id: 'global_storage', label: 'Storage' },
      { id: 'global_cost', label: 'Cost and billing' }, { id: 'global_performance', label: 'Performance' },
      { id: 'global_channel', label: 'Channels and connections' }, { id: 'global_activity', label: 'Activity and status' },
      { id: 'global_featured', label: 'Featured and trending' }, { id: 'global_trigger', label: 'Triggers and automation' },
    ],
  },
  {
    id: 'categories', title: 'Agent categories', description: 'The picture of an agent in each category.', startsOpen: false,
    places: [
      { id: 'analytics', label: 'Analytics' }, { id: 'business', label: 'Business' },
      { id: 'communication', label: 'Communication' }, { id: 'design', label: 'Design' },
      { id: 'development', label: 'Development' }, { id: 'education', label: 'Education' },
      { id: 'general', label: 'General' }, { id: 'hr', label: 'HR' }, { id: 'legal', label: 'Legal' },
      { id: 'marketing', label: 'Marketing' }, { id: 'productivity', label: 'Productivity' },
      { id: 'research', label: 'Research' }, { id: 'sales', label: 'Sales' }, { id: 'support', label: 'Support' },
      { id: 'writing', label: 'Writing' }, { id: 'custom', label: 'Custom' },
    ],
  },
  {
    id: 'skills', title: 'Skill domains', description: 'The icon on the badge of a skill in each domain.', startsOpen: false,
    places: [
      { id: 'cognitive', label: 'Cognitive' }, { id: 'technical', label: 'Technical' },
      { id: 'communication_skill', label: 'Communication' }, { id: 'analytical', label: 'Analytical' },
      { id: 'creative', label: 'Creative' }, { id: 'system', label: 'System and infrastructure' },
    ],
  },
]

// The style card
export const STYLE_TITLE = 'Icon style'
export const STYLE_LINE = 'How every icon on this install is drawn. A style is used as soon as you choose it.'
export const IN_USE = 'In use'

// The side column
export const FACTS_TITLE = 'Across the install'
export const FACTS_LINE = 'Every person on this install sees these icons: in the menu, and on agents, skills and Playbooks.'

/** "37 of 49 places have an icon." */
export function assignedLine(assigned: number, of: number): string {
  return `${assigned} of ${of} places have an icon.`
}

/** A closed card's line: "7 of 11 have an icon". */
export function groupSummary(assigned: number, of: number): string {
  return `${assigned} of ${of} have an icon`
}

/** The icon list's name in "<label> was not saved." */
export const MAPPINGS_PART_LABEL = 'The icon list'

/** What keeps working while the section could not be read. */
export const FAILED_DETAIL = 'The icons in use stay as they are.'
