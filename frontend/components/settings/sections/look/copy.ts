/**
 * PRD-301 §4.7 — the words of the look part of the two Appearance pages (a person's own and the workspace's): the
 * head, the presets, the four group cards, the contrast results, the locks, the preview and how the layers work.
 */
import type {
  Density,
  HeadingCase,
  LockableGroup,
  Motion,
  Shadow,
  StudioColourField,
  StudioTone,
} from '@/lib/studio-look/contract'
import { joinWords } from '@/components/shared/page/page-copy'
import type { LookLayer } from '@/lib/studio-look/draft'
import type { LookGroup } from '@/lib/studio-look/draft-compare'

// The head
export function basedOn(name: string): string {
  return `Based on ${name}`
}
export const EDITED = 'Edited'
export const RESET = 'Reset'
export const RESET_TO_PRESET = 'Reset to preset'
export const RESET_HELP = 'Back to the workspace look. Nothing changes until you save.'
export const RESET_TO_PRESET_HELP = 'Back to the preset as it ships. Nothing changes until you save.'

// The presets
export const PRESETS_TITLE = 'Presets'
export const PRESETS_LINE = 'Picking one replaces every value below. Anything you change after that marks it Edited.'
export const WORKSPACE_LOOK_CARD = 'Workspace look'
export const WORKSPACE_LOOK_CARD_LINE = 'The look your workspace set, with nothing of yours on top.'
/** The type sample a preset card draws. */
export const TYPE_SAMPLE = 'Aa'

// The groups (the draft's areas and the cards' titles)
export const GROUP_TITLES: Readonly<Record<LookGroup, string>> = {
  colours: 'Colours',
  fonts: 'Fonts',
  shape: 'Shape',
  density: 'Density and motion',
}
export const GROUP_LINES: Readonly<Record<LookGroup, string>> = {
  colours: 'Accent, background, surface, text and border, for Light and for Dark. Every pair is held to WCAG AA.',
  fonts: 'Body, headings and code, from the bundled list.',
  shape: 'Corners, borders and shadows.',
  density: 'How much room controls take, and how much moves. Always each person’s own.',
}
export const DENSITY_WORKSPACE_LINE = 'The workspace default. Each member may still change their own.'

// The locks
export const LOCK_LABEL = 'Lock for members'
export function lockHelp(group: LockableGroup): string {
  return `Members keep this workspace’s ${GROUP_TITLES[group].toLowerCase()} and cannot change them.`
}
export const LOCKED_WORD = 'Locked'
export const UNLOCKED_WORD = 'Members may change'
export const SET_BY_WORKSPACE = 'Set by your workspace'

// Colours
export const TONE_LABELS: Readonly<Record<StudioTone, string>> = { light: 'Light', dark: 'Dark' }
export const EDITING_TONE = 'Tone'
export const COLOUR_LABELS: Readonly<Record<StudioColourField, string>> = {
  accent: 'Accent',
  background: 'Background',
  surface: 'Surface',
  text: 'Text',
  border: 'Border',
}
export function pickerLabel(field: StudioColourField, tone: StudioTone): string {
  return `${COLOUR_LABELS[field]} colour, ${TONE_LABELS[tone]}`
}
export function hexLabel(field: StudioColourField, tone: StudioTone): string {
  return `${COLOUR_LABELS[field]} hex, ${TONE_LABELS[tone]}`
}
export const HEX_INVALID = 'A colour is six hex digits, like #1f6feb.'
export const STUDIO_OWN_COLOURS_LINE = 'These are Studio’s own colours. Change one to start your own from them.'
export function otherToneLabel(from: StudioTone): string {
  return `Make ${TONE_LABELS[from === 'light' ? 'dark' : 'light']} from ${TONE_LABELS[from]}`
}
export const OTHER_TONE_HELP =
  'Swaps ground and ink: the other tone’s background is this text, its text this background; surface, border and accent are mixed from them.'
export const EVERY_PAIR_READS = 'Every pair reads.'
export function pairsFail(count: number): string {
  return count === 1 ? 'One pair does not read.' : `${count} pairs do not read.`
}
/** "2.8:1, needs 4.5:1". */
export function ratioLine(ratio: number, needed: number): string {
  return `${ratio.toFixed(1)}:1, needs ${needed.toFixed(1)}:1`
}
export const FIX = 'Fix'
export function fixLabel(field: StudioColourField, tone: StudioTone): string {
  return `Fix ${COLOUR_LABELS[field].toLowerCase()} colour, ${TONE_LABELS[tone]}`
}

// Fonts
export const FONT_LABELS = {
  body: 'Body',
  heading: 'Headings',
  code: 'Code',
  headingWeight: 'Heading weight',
  headingCase: 'Heading case',
} as const
export const CASE_LABELS: Readonly<Record<HeadingCase, string>> = {
  'as-written': 'As written',
  uppercase: 'Capitals',
  'small-caps': 'Small capitals',
}
export function weightMoved(font: string, weight: number): string {
  return `${font} does not ship the weight you had, so headings moved to ${weight}, the nearest it has.`
}

// Shape
export const SHAPE_LABELS = { radius: 'Corner radius', borderWidth: 'Border width', shadow: 'Shadow' } as const
export const RADIUS_SLIDER_LABEL = 'Corner radius, slider'
export function pixels(value: number): string {
  return `${value} px`
}
export const SHADOW_LABELS: Readonly<Record<Shadow, string>> = {
  none: 'None',
  soft: 'Soft',
  raised: 'Raised',
  offset: 'Offset',
}

// Density and motion
export const DENSITY_LABEL = 'Density'
export const MOTION_LABEL = 'Motion'
export const DENSITY_LABELS: Readonly<Record<Density, string>> = { compact: 'Compact', standard: 'Standard', roomy: 'Roomy' }
export const MOTION_LABELS: Readonly<Record<Motion, string>> = { full: 'Full', reduced: 'Reduced', off: 'Off' }

// Save
/** The look's name on each page: its heading, its part of the Save, and what did not load. */
export const LOOK_TITLES: Readonly<Record<LookLayer, string>> = { mine: 'Your look', workspace: 'Workspace look' }
export function saveBlocked(count: number): string {
  return `Save is off until every colour pair reads: ${pairsFail(count).toLowerCase()}`
}
export const SERVER_REFUSED_TITLE = 'The server did not take this look'

// The preview
export const PREVIEW_TITLE = 'Preview'
export const PREVIEW_TONE = 'Preview tone'
export const PREVIEW_SAMPLE = {
  agent: 'Research analyst',
  agentLine: 'Reads the week’s reports and writes the summary.',
  chips: ['Reports', 'Weekly'] as readonly string[],
  primary: 'Run now',
  outline: 'Edit',
  tableHeads: ['Task', 'Status'] as readonly string[],
  rows: [
    { task: 'Collect sales figures', status: 'Done', variant: 'default' },
    { task: 'Draft the summary', status: 'Running', variant: 'secondary' },
    { task: 'Send to the team', status: 'Failed', variant: 'destructive' },
  ] as const,
  inputLabel: 'Name',
  inputValue: 'Weekly summary',
  question: 'How did sales do this week?',
  answer: 'Up 4% on last week, led by the new plans.',
} as const

// How the layers work (the side column), and the note under an installed theme
export const LAYERS_MINE =
  'Your workspace sets the look everyone starts from. What you change here is only yours, and it follows the workspace look in everything you leave alone.'
export const LAYERS_WORKSPACE =
  'Every member starts from this look. Each may change their own on top, except in the groups you lock. Density and motion are always theirs.'
export const THEME_LOOKS_TITLE = 'Your theme has its own looks'
export const THEME_LOOKS_LINE =
  'The theme you use now has looks of its own. This look paints Studio, and applies while you use Studio.'
export const THEME_LOOKS_LINK = 'Make it yours'
export const FAILED_DETAIL = 'Studio keeps the look it has now.'

// Saved looks (a person's own page only)
export const SAVE_AS = 'Save as…'
export const SAVE_AS_TITLE = 'Save this look'
export const SAVE_AS_LINE = 'Keeps the look as you see it now, every group, under a name. Your look itself does not change.'
export const SAVE_AS_CONFIRM = 'Save look'
export const NAME_LABEL = 'Name'
export function nameCount(length: number, max: number): string {
  return `${length} of ${max}`
}
export const NAME_HELP = 'Up to 40 characters of plain text.'
export const CANCEL = 'Cancel'
export function savedFull(max: number): string {
  return `You have ${max} saved looks, the most there can be. Delete one to save another.`
}
export const SAVED_TITLE = 'Your saved looks'
export const SAVED_LINE = 'Apply one to make it your look, then Save. Renaming and deleting take effect at once.'
/** The closed card's line. */
export function savedCount(count: number): string {
  if (count === 0) return 'None saved yet'
  return count === 1 ? '1 saved look' : `${count} saved looks`
}
export const SAVED_EMPTY = 'No saved looks yet. Use Save as… to keep the look you see under a name.'
export const APPLY = 'Apply'
export const RENAME = 'Rename'
export const DELETE = 'Delete'
export function applyLabel(name: string): string {
  return `Apply ${name}`
}
export function renameLabel(name: string): string {
  return `Rename ${name}`
}
export function deleteLabel(name: string): string {
  return `Delete ${name}`
}
export const RENAME_TITLE = 'Rename saved look'
export const RENAME_CONFIRM = 'Rename'
export function renameLine(name: string): string {
  return `A new name for ${name}. The look it keeps does not change.`
}
export function deleteTitle(name: string): string {
  return `Delete ${name}?`
}
export const DELETE_LINE = 'The saved look goes from your list. Your look itself does not change. This cannot be undone.'
export const SAVED_LOOK_NOT_CHANGED = 'Your saved looks were not changed. Try again in a moment.'
/** After applying a saved look while the workspace locks some groups. */
export function lockedNotApplied(groups: readonly string[]): string {
  return `${joinWords(groups)} stayed as your workspace set them: they are locked.`
}
