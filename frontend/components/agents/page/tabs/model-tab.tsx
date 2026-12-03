'use client'

/**
 * PRD-291 §4.3, §4.4 — the Model tab: two runtimes, three editions, one page.
 *
 * - Runtime (an API model, or a session on the person's machine) is drawn only while the server says
 *   session mode is on (D19, `useSessionModeOn`), never by the edition's name, with the note "What the
 *   choice changes" beside it.
 * - An API agent gets PRD-287's closed field and its five settings. A session agent gets the session line,
 *   CLI, Model (optional), the workspace folder group and the session tools, and none of the five settings
 *   (D18): their stored values stay in the model_config, untouched, for a return to an API model.
 * - A session agent where session mode is off says so and offers the move to an API model; a session
 *   agent while session mode is not yet known shows its line only.
 * - Under either runtime: Runtime profile, a Lean agent's allowed models and Memory profile.
 *
 * §4.9a, laid out from the tab's own width: the main column (a card with the tab's title) holds where it
 * runs, the model and the profile; the side column (a card that begins with its first field) holds what is
 * set once: an API agent's five settings, or a session agent's tools (`modelTabSide`). The two notices have
 * nothing for a side, so none is drawn and the main card keeps to a readable width.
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
import { READABLE_CLASS, TabColumns, type TabSideWidth } from '../tab-layout'
import { ApiModelShape } from './model/api-model-shape'
import { MODEL_TAB_HINT, MODEL_TAB_TITLE } from './model/model-copy'
import { ModelSettings } from './model/model-settings'
import {
  modelTabShape, modelTabSide, showsRuntimeChoice, type ModelTabShape, type ModelTabSide,
} from './model/model-tab-model'
import { RuntimeChoice } from './model/runtime-choice'
import { SessionLine, SessionShape } from './model/session-shape'
import { SessionOffNotice } from './model/session-off-notice'
import { SessionToolsSection } from './model/session-tools-section'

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
  const { form, setRuntimeField, setModelConfig } = useSettingsDraft()
  switch (shape) {
    case 'session':
      return <SessionShape value={form.runtime_fields} onChange={setRuntimeField} canEdit={canEdit} />
    case 'session-off':
      return <SessionOffNotice canEdit={canEdit} failed={sessionMode.failed} onMoveToApi={() => setRuntimeField('runtime', 'api')} />
    case 'session-unknown':
      return <SessionLine />
    default:
      return <ApiModelShape config={form.model_config} canEdit={canEdit} onChange={setModelConfig} />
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
function SideCard({ side }: { side: ModelTabSide }) {
  const { agentId, agent, canEdit } = useAgentPage()
  const { form, setRuntimeField, setModelConfig } = useSettingsDraft()
  return (
    <Card className={CARD_CLASS} data-testid="model-side-card">
      <CardContent className="min-w-0 break-words pt-6">
        {side === 'sliders' ? (
          <ModelSettings config={form.model_config} canEdit={canEdit} onChange={setModelConfig} />
        ) : (
          <SessionToolsSection
            agentId={agentId} value={form.runtime_fields} onChange={setRuntimeField} canEdit={canEdit} savedGaps={agent.session_tool_gaps}
          />
        )}
      </CardContent>
    </Card>
  )
}

export default function ModelTab() {
  const sessionMode = useSessionMode()
  const { form } = useSettingsDraft()
  const shape = modelTabShape(form.runtime_fields.runtime, sessionMode.on)
  const side = modelTabSide(shape)
  const main = <MainCard shape={shape} sessionMode={sessionMode} />
  return (
    <div data-testid="agent-tab-model">
      {side ? (
        <TabColumns main={main} side={<SideCard side={side} />} sideWidth={SIDE_WIDTH[side]} />
      ) : (
        <div className={READABLE_CLASS} data-testid="model-main-only">{main}</div>
      )}
    </div>
  )
}
