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
 * §4.9a, laid out from the tab's own width: the main column (a card with the tab's title) holds where it
 * runs, the model and the profile; the side column (a card that begins with its first field) holds what is
 * set once: an API agent's five settings, or a session agent's tools (`modelTabSide`). The two notices have
 * nothing for a side, nor has a session agent whose tool reads answered with nothing: then `side={null}`.
 * `TabColumns` is always drawn in the same place, so the main card stays mounted (its fields and the profile
 * rows' read) when the side comes or goes. The side is never an empty box: while the session tool reads are
 * out it says so, and says so when the saved agent's read failed (`sessionSideOf`).
 *
 * Every field writes to the page's settings form (`setRuntimeField`, `setModelConfig`) and the page's
 * Save sends it: this tab saves nothing itself, and both columns write the one form. A viewer reads every
 * field as text.
 */
import { Bot } from 'lucide-react'

import { AgentProfileFields } from '@/components/agents/agent-profile-fields'
import type { RuntimeKind } from '@/components/agents/runtime-section'
import { useSessionMode, type SessionModeState } from '@/components/agents/use-session-mode'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { useAgentPage } from '../agent-page-context'
import { useSettingsDraft } from '../draft/settings-draft'
import { READABLE_CLASS, TabColumns, type TabSideWidth } from '@/components/shared/page/columns'
import { ApiModelShape } from './model/api-model-shape'
import { MODEL_TAB_HINT, MODEL_TAB_TITLE } from './model/model-copy'
import { ModelSettings } from './model/model-settings'
import {
  modelTabShape, modelTabSide, sessionSideOf, showsRuntimeChoice, type ModelTabShape, type ModelTabSide, type SessionSide,
} from './model/model-tab-model'
import { RuntimeChoice } from './model/runtime-choice'
import { SessionLine, SessionShape } from './model/session-shape'
import { SessionOffNotice } from './model/session-off-notice'
import { SessionToolsSection } from './model/session-tools-section'
import { ThinkingLevelField } from './model/thinking-level-field'
import { useSessionToolReads, type SessionToolReads } from './model/use-session-reads'

/** Both columns are cards, as the tab's one card was. */
const CARD_CLASS = 'bg-secondary/30 border-border/30'
/** The sliders sit in the narrow side; the session tools' rows, each with a description and a tick, in the wide one. */
const SIDE_WIDTH: Record<ModelTabSide, TabSideWidth> = { sliders: 'narrow', 'session-tools': 'wide' }

interface ShapeProps {
  readonly shape: ModelTabShape
  readonly sessionMode: SessionModeState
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

function RuntimeRow({ sessionMode }: Pick<ShapeProps, 'sessionMode'>) {
  const { canEdit } = useAgentPage()
  const { form, setRuntimeField } = useSettingsDraft()
  if (!showsRuntimeChoice(sessionMode.on)) return null
  const choose = (runtime: RuntimeKind) => setRuntimeField('runtime', runtime)
  return <RuntimeChoice value={form.runtime_fields.runtime} onChange={choose} canEdit={canEdit} />
}

function ProfileRows() {
  const { agentId, canEdit } = useAgentPage()
  const { form, setRuntimeField } = useSettingsDraft()
  return <AgentProfileFields agentId={agentId} value={form.runtime_fields} onChange={setRuntimeField} canEdit={canEdit} />
}

/** The main column: today's card, with its title and hint: Runtime, the shape's main part, the profile. */
function MainCard({ shape, sessionMode }: ShapeProps) {
  return (
    <Card className={CARD_CLASS} data-testid="model-main-card">
      <CardHeader>
        <CardTitle className="text-base flex items-center gap-2">
          <Bot className="h-5 w-5 text-[hsl(var(--agent))]" />
          {MODEL_TAB_TITLE}
        </CardTitle>
        <p className={`text-sm text-muted-foreground ${READABLE_CLASS}`}>{MODEL_TAB_HINT}</p>
      </CardHeader>
      <CardContent className="space-y-6">
        <RuntimeRow sessionMode={sessionMode} />
        <ModelShape shape={shape} sessionMode={sessionMode} />
        <ProfileRows />
      </CardContent>
    </Card>
  )
}

/** The side column: a card with no title of its own, beginning with its first field. */
interface SideCardProps {
  readonly side: ModelTabSide
  /** The session tool reads and where they stand; used for `session-tools`. */
  readonly reads: SessionToolReads
  readonly sessionSide: SessionSide
}

function SideCard({ side, reads, sessionSide }: SideCardProps) {
  const { agent, canEdit } = useAgentPage()
  const { form, setRuntimeField, setModelConfig } = useSettingsDraft()
  return (
    <Card className={CARD_CLASS} data-testid="model-side-card">
      <CardContent className="min-w-0 break-words pt-6">
        {side === 'sliders' ? (
          <ModelSettings config={form.model_config} canEdit={canEdit} onChange={setModelConfig} />
        ) : (
          <SessionToolsSection
            value={form.runtime_fields} onChange={setRuntimeField} canEdit={canEdit} savedGaps={agent.session_tool_gaps}
            reads={reads} state={sessionSide}
          />
        )}
      </CardContent>
    </Card>
  )
}

export default function ModelTab() {
  const sessionMode = useSessionMode()
  const { agentId, agent } = useAgentPage()
  const { form } = useSettingsDraft()
  const shape = modelTabShape(form.runtime_fields.runtime, sessionMode.on)
  // Session reads, made only for a session agent while session mode is on (they answer 404 otherwise).
  const reads = useSessionToolReads(agentId, form.runtime_fields.cli_session_tool_groups, shape === 'session')
  const sessionSide = sessionSideOf(reads, agent.session_tool_gaps)
  const side = modelTabSide(shape, sessionSide)
  return (
    <div data-testid="agent-tab-model">
      <TabColumns
        main={<MainCard shape={shape} sessionMode={sessionMode} />}
        side={side ? <SideCard side={side} reads={reads} sessionSide={sessionSide} /> : null}
        sideWidth={side ? SIDE_WIDTH[side] : undefined}
      />
    </div>
  )
}
