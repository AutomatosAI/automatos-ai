/**
 * PRD-315 6.5 — the Model tab's cards: which each shape has, which hold edits not yet saved, and the one line a
 * closed card says its value in (a setting's own line is `model-settings-model.ts`'s). Pure.
 */
import { sessionGapLines, type RuntimeFields } from '@/components/agents/runtime-section'
import {
  MEMORY_PROFILE_LABEL, WORKSPACE_DEFAULT_NAME, WORKSPACE_DEFAULT_VALUE, savedMemoryProfile, shownMemoryProfile,
} from '@/components/agents/memory-profile-model'
import { RUNTIME_PROFILE_LABEL, RUNTIME_PROFILE_OPTIONS, savedRuntimeProfile } from '@/components/agents/runtime-profile-model'
import { workspaceGaps } from '@/components/agents/session-tool-groups-model'
import type { SessionToolGapEntry } from '@/types/session-tools'
import type { SettingsForm } from '../../draft/settings-draft'
import { onOfNamed } from '../tools/tools-copy'
import { SESSION_TOOLS_FAILED, SESSION_TOOLS_LOADING, notesToRead, toolCount } from './model-copy'
import { ADVANCED_SETTINGS, OWN_CARD_SETTINGS } from './model-settings-model'
import type { ModelTabShape, SessionSide } from './model-tab-model'
import type { SessionToolReads } from './use-session-reads'

/** The card that stays open: the model, and an API agent's thinking level. */
export const MODEL_CARD = 'model'
/** The cards that open and close. A setting's own card has the setting's key. */
export const RUNTIME_CARD = 'runtime'
export const FOLDER_CARD = 'folder'
export const PROFILES_CARD = 'profiles'
export const ADVANCED_CARD = 'advanced'
export const SESSION_TOOLS_CARD = 'session-tools'

const API_CARDS: readonly string[] = [RUNTIME_CARD, PROFILES_CARD, ...OWN_CARD_SETTINGS.map((setting) => setting.key), ADVANCED_CARD]
const SESSION_CARDS: readonly string[] = [RUNTIME_CARD, FOLDER_CARD, PROFILES_CARD, SESSION_TOOLS_CARD]
const NOTICE_CARDS: readonly string[] = [PROFILES_CARD]

/** The cards that open and close in each shape. */
export const CARDS_OF: Readonly<Record<ModelTabShape, readonly string[]>> = {
  api: API_CARDS,
  session: SESSION_CARDS,
  'session-off': NOTICE_CARDS,
  'session-unknown': NOTICE_CARDS,
}

type ModelForm = Pick<SettingsForm, 'model_config' | 'runtime_fields' | 'thinking_level'>

/** The runtime fields each card holds. */
const RUNTIME_KEYS: Readonly<Record<string, readonly (keyof RuntimeFields)[]>> = {
  [MODEL_CARD]: ['cli_provider', 'cli_model'],
  [RUNTIME_CARD]: ['runtime'],
  [FOLDER_CARD]: ['cli_working_directory', 'cli_worktree', 'cli_permission_mode'],
  [PROFILES_CARD]: ['runtime_profile', 'model_allow_list', 'memory_profile'],
  [SESSION_TOOLS_CARD]: ['cli_session_tool_groups'],
}

/** The model_config keys each card holds. */
const CONFIG_KEYS: Readonly<Record<string, readonly string[]>> = {
  [MODEL_CARD]: ['provider', 'model_id'],
  ...Object.fromEntries(OWN_CARD_SETTINGS.map(({ key }) => [key, [key]])),
  [ADVANCED_CARD]: ADVANCED_SETTINGS.map(({ key }) => key),
}

function differs(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) !== JSON.stringify(b)
}

/** The cards that hold an edit not yet saved. */
export function unsavedCards(form: ModelForm, saved: ModelForm): ReadonlySet<string> {
  const runtime = Object.keys(RUNTIME_KEYS).filter((card) =>
    RUNTIME_KEYS[card].some((key) => differs(form.runtime_fields[key], saved.runtime_fields[key])))
  const config = Object.keys(CONFIG_KEYS).filter((card) =>
    CONFIG_KEYS[card].some((key) => differs(form.model_config[key], saved.model_config[key])))
  const thinking = form.thinking_level === saved.thinking_level ? [] : [MODEL_CARD]
  return new Set([...runtime, ...config, ...thinking])
}

/** The two profiles, the person's pick over the saved one, as their fields show them. */
export function profilesLine(agent: unknown, fields: RuntimeFields): string {
  const saved = savedRuntimeProfile(agent)
  const profile = saved.systemAgent ? saved.profile : fields.runtime_profile ?? saved.profile
  const runtime = RUNTIME_PROFILE_OPTIONS.find((option) => option.id === profile)?.label ?? profile
  const shown = shownMemoryProfile(fields.memory_profile, savedMemoryProfile(agent))
  const memory = shown === WORKSPACE_DEFAULT_VALUE ? WORKSPACE_DEFAULT_NAME : shown
  return `${RUNTIME_PROFILE_LABEL}: ${runtime}. ${MEMORY_PROFILE_LABEL}: ${memory}.`
}

type Gaps = readonly SessionToolGapEntry[] | null

/** The session tools have something a person must see: a read that failed, or something a session cannot use. */
export function sessionToolsWarn(side: SessionSide, reads: SessionToolReads, savedGaps: Gaps): boolean {
  return side === 'failed'
    || workspaceGaps(reads.preview.gaps ?? savedGaps).length > 0
    || sessionGapLines(savedGaps).some((gap) => gap.cannotUse)
}

/** What a session can use, in a line: how many groups are on and which, and how many notes the card holds. */
export function sessionToolsLine(side: SessionSide, reads: SessionToolReads, picked: string[] | undefined, savedGaps: Gaps): string {
  if (side === 'loading') return SESSION_TOOLS_LOADING
  if (side === 'failed') return SESSION_TOOLS_FAILED
  const { preview: { groups, gaps }, sessionTools: { tools } } = reads
  const selection = picked ?? groups?.enabled ?? []
  const on = groups
    ? onOfNamed(groups.available.filter((group) => selection.includes(group.id)).map((group) => group.label), groups.available.length)
    : toolCount(tools.length)
  const notes = workspaceGaps(gaps ?? savedGaps).length + sessionGapLines(savedGaps).length
  return notes === 0 ? on : `${on}. ${notesToRead(notes)}`
}
