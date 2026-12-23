'use client'

/**
 * PRD-291 §4.3, §4.4 — the Model tab: two runtimes, three editions, one page.
 *
 * - Runtime (an API model, or a session on the person's machine) is drawn only while the server says
 *   session mode is on (D19, `useSessionModeOn`), never by the edition's name, with the note "What the
 *   choice changes" beside it.
 * - An API agent gets PRD-287's closed field, its own thinking level (PRD-293 D26 as amended 18 Dec 2026) and
 *   its five settings. A session agent gets the session line,
 *   CLI, Model (optional), the workspace folder group and the session tools, and none of the five settings
 *   (D18): their stored values stay in the model_config, untouched, for a return to an API model.
 * - A session agent where session mode is off says so and offers the move to an API model; a session
 *   agent while session mode is not yet known shows its line only.
 * - Under either runtime: Runtime profile, a Lean agent's allowed models and Memory profile.
 *
 * PRD-315 6.5: the model and the thinking level are in the one card that stays open. Every other choice is in a
 * card that starts closed and says its value in one line (`model/model-cards.ts`), remembered in this browser.
 * A closed card keeps its fields mounted, and says "Unsaved" when it holds an edit.
 *
 * §4.9a, laid out from the tab's own width: the main column holds the model, where it runs and the profiles;
 * the side column holds what is set once: an API agent's five settings, or a session agent's tools
 * (`modelTabSide`). The two notices have nothing for a side, nor has a session agent whose tool reads answered
 * with nothing: then `side={null}`. `TabColumns` is always drawn in the same place, so the main cards stay
 * mounted (their fields and the profile rows' read) when the side comes or goes. The side is never an empty
 * box: while the session tool reads are out it says so, and says so when the saved agent's read failed
 * (`sessionSideOf`).
 *
 * Every field writes to the page's settings form (`setRuntimeField`, `setModelConfig`) and the page's
 * Save sends it: this tab saves nothing itself, and both columns write the one form. A viewer reads every
 * field as text.
 */
import { useMemo } from 'react'

import { AgentProfileFields } from '@/components/agents/agent-profile-fields'
import { useSessionMode, type SessionModeState } from '@/components/agents/use-session-mode'
import { OpenCloseAll, SettingsCard } from '@/components/shared/fold/settings-card'
import type { CardState } from '@/components/shared/fold/use-card-state'
import { useAgentPage } from '../agent-page-context'
import { useSettingsDraft } from '../draft/settings-draft'
import { TabColumns, type TabSideWidth } from '@/components/shared/page/columns'
import { ApiModelShape } from './model/api-model-shape'
import { FolderCard } from './model/folder-card'
import {
  CARDS_OF, FOLDER_CARD, MODEL_CARD, PROFILES_CARD, RUNTIME_CARD, SESSION_TOOLS_CARD, profilesLine, sessionToolsLine,
  sessionToolsWarn, unsavedCards,
} from './model/model-cards'
import {
  MODEL_TAB_HINT, MODEL_TAB_TITLE, PROFILES_LINE, PROFILES_TITLE, RUNTIME_LABEL, RUNTIME_LINE, SESSION_CARD_LINE, SESSION_CARD_TITLE,
} from './model/model-copy'
import { ModelSettings } from './model/model-settings'
import {
  modelTabShape, modelTabSide, sessionSideOf, showsRuntimeChoice, type ModelTabShape, type ModelTabSide, type SessionSide,
} from './model/model-tab-model'
import { RuntimeChoice, runtimeLabel } from './model/runtime-choice'
import { SessionLine, SessionShape } from './model/session-shape'
import { SessionOffNotice } from './model/session-off-notice'
import { SessionToolsSection } from './model/session-tools-section'
import { ThinkingLevelField } from './model/thinking-level-field'
import { useModelCards } from './model/use-model-cards'
import { useSessionToolReads, type SessionToolReads } from './model/use-session-reads'

/** The space between the cards of a column. */
const CARD_GAP = '0.75rem'
/** The sliders sit in the narrow side; the session tools' rows, each with a description and a tick, in the wide one. */
const SIDE_WIDTH: Record<ModelTabSide, TabSideWidth> = { sliders: 'narrow', 'session-tools': 'wide' }

interface ShapeProps {
  readonly shape: ModelTabShape
  readonly sessionMode: SessionModeState
}

/** What the tab's cards share: which are open, and which hold an edit not yet saved. */
interface CardsProps {
  readonly cards: CardState
  readonly unsaved: ReadonlySet<string>
}

function ModelShape({ shape, sessionMode }: ShapeProps) {
  const { canEdit } = useAgentPage()
  const { form, setField, setRuntimeField, setModelConfig } = useSettingsDraft()
  switch (shape) {
    case 'session':
      return <SessionShape value={form.runtime_fields} onChange={setRuntimeField} canEdit={canEdit} />
    case 'session-off':
      return <SessionOffNotice canEdit={canEdit} failed={sessionMode.failed} onMoveToApi={() => setRuntimeField('runtime', 'api')} />
    case 'session-unknown':
      return <SessionLine />
    default:
      return (
        <>
          <ApiModelShape config={form.model_config} canEdit={canEdit} onChange={setModelConfig} />
          <ThinkingLevelField
            config={form.model_config} level={form.thinking_level} canEdit={canEdit}
            onChange={(level) => setField('thinking_level', level)}
          />
        </>
      )
  }
}

/** The card that stays open: the model, and an API agent's thinking level. */
function ModelCard({ shape, sessionMode, unsaved }: ShapeProps & Pick<CardsProps, 'unsaved'>) {
  return (
    <SettingsCard alwaysOpen title={MODEL_TAB_TITLE} description={MODEL_TAB_HINT} unsaved={unsaved.has(MODEL_CARD)} testId="model-main-card">
      <div className="space-y-4 pb-3 pt-2"><ModelShape shape={shape} sessionMode={sessionMode} /></div>
    </SettingsCard>
  )
}

function RuntimeCard({ cards, unsaved }: CardsProps) {
  const { canEdit } = useAgentPage()
  const { form, setRuntimeField } = useSettingsDraft()
  const { runtime } = form.runtime_fields
  return (
    <SettingsCard title={RUNTIME_LABEL} description={RUNTIME_LINE} summary={runtimeLabel(runtime)}
      unsaved={unsaved.has(RUNTIME_CARD)} testId="model-card-runtime" {...cards.bind(RUNTIME_CARD)}>
      <RuntimeChoice value={runtime} onChange={(next) => setRuntimeField('runtime', next)} canEdit={canEdit} />
    </SettingsCard>
  )
}

function ProfilesCard({ cards, unsaved }: CardsProps) {
  const { agentId, agent, canEdit } = useAgentPage()
  const { form, setRuntimeField } = useSettingsDraft()
  return (
    <SettingsCard title={PROFILES_TITLE} description={PROFILES_LINE} summary={profilesLine(agent, form.runtime_fields)}
      unsaved={unsaved.has(PROFILES_CARD)} testId="model-card-profiles" {...cards.bind(PROFILES_CARD)}>
      <AgentProfileFields agentId={agentId} value={form.runtime_fields} onChange={setRuntimeField} canEdit={canEdit} />
    </SettingsCard>
  )
}

/** The main column: the model, where it runs, a session's folder, the profiles. */
function MainCards({ shape, sessionMode, cards, unsaved }: ShapeProps & CardsProps) {
  const { canEdit } = useAgentPage()
  const { form, setRuntimeField } = useSettingsDraft()
  return (
    <>
      <ModelCard shape={shape} sessionMode={sessionMode} unsaved={unsaved} />
      {showsRuntimeChoice(sessionMode.on) && <RuntimeCard cards={cards} unsaved={unsaved} />}
      {shape === 'session' && (
        <FolderCard value={form.runtime_fields} onChange={setRuntimeField} canEdit={canEdit}
          opening={cards.bind(FOLDER_CARD)} unsaved={unsaved.has(FOLDER_CARD)} />
      )}
      <ProfilesCard cards={cards} unsaved={unsaved} />
    </>
  )
}

interface SideCardsProps extends CardsProps {
  readonly side: ModelTabSide
  /** The session tool reads and where they stand; used for `session-tools`. */
  readonly reads: SessionToolReads
  readonly sessionSide: SessionSide
}

function SessionToolsCard({ reads, sessionSide, cards, unsaved }: Omit<SideCardsProps, 'side'>) {
  const { agent, canEdit } = useAgentPage()
  const { form, setRuntimeField } = useSettingsDraft()
  const gaps = agent.session_tool_gaps
  return (
    <SettingsCard title={SESSION_CARD_TITLE} description={SESSION_CARD_LINE}
      summary={sessionToolsLine(sessionSide, reads, form.runtime_fields.cli_session_tool_groups, gaps)}
      unsaved={unsaved.has(SESSION_TOOLS_CARD)} testId="model-card-session-tools" {...cards.bind(SESSION_TOOLS_CARD)}>
      <SessionToolsSection value={form.runtime_fields} onChange={setRuntimeField} canEdit={canEdit} savedGaps={gaps} reads={reads} state={sessionSide} />
    </SettingsCard>
  )
}

/** The side column: an API agent's five settings, or a session agent's tools. */
function SideCards({ side, ...session }: SideCardsProps) {
  const { canEdit } = useAgentPage()
  const { form, setModelConfig } = useSettingsDraft()
  return (
    <div className="min-w-0 break-words" data-testid="model-side-card">
      {side === 'sliders'
        ? <ModelSettings config={form.model_config} canEdit={canEdit} onChange={setModelConfig} cards={session.cards} unsaved={session.unsaved} />
        : <SessionToolsCard {...session} />}
    </div>
  )
}

export default function ModelTab() {
  const sessionMode = useSessionMode()
  const { agentId, agent } = useAgentPage()
  const { form, saved } = useSettingsDraft()
  const shape = modelTabShape(form.runtime_fields.runtime, sessionMode.on)
  // Session reads, made only for a session agent while session mode is on (they answer 404 otherwise).
  const reads = useSessionToolReads(agentId, form.runtime_fields.cli_session_tool_groups, shape === 'session')
  const sessionSide = sessionSideOf(reads, agent.session_tool_gaps)
  const side = modelTabSide(shape, sessionSide)
  const cards = useModelCards(shape, sessionToolsWarn(sessionSide, reads, agent.session_tool_gaps))
  const unsaved = useMemo(() => unsavedCards(form, saved), [form, saved])
  return (
    <div data-testid="agent-tab-model" className="space-y-4">
      {CARDS_OF[shape].length > 1 && <OpenCloseAll cards={cards} />}
      <TabColumns
        main={<MainCards shape={shape} sessionMode={sessionMode} cards={cards} unsaved={unsaved} />}
        side={side ? <SideCards side={side} reads={reads} sessionSide={sessionSide} cards={cards} unsaved={unsaved} /> : null}
        sideWidth={side ? SIDE_WIDTH[side] : undefined}
        cardGap={CARD_GAP}
      />
    </div>
  )
}
