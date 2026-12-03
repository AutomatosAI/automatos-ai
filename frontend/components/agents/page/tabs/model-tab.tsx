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
 * Every field writes to the page's settings form (`setRuntimeField`, `setModelConfig`) and the page's
 * Save sends it: this tab saves nothing itself. A viewer reads every field as text.
 */
import { Bot } from 'lucide-react'

import { AgentProfileFields } from '@/components/agents/agent-profile-fields'
import type { RuntimeKind } from '@/components/agents/runtime-section'
import { useSessionMode, type SessionModeState } from '@/components/agents/use-session-mode'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { useAgentPage } from '../agent-page-context'
import { useSettingsDraft } from '../draft/settings-draft'
import { ApiModelShape } from './model/api-model-shape'
import { MODEL_TAB_HINT, MODEL_TAB_TITLE } from './model/model-copy'
import { modelTabShape, showsRuntimeChoice } from './model/model-tab-model'
import { RuntimeChoice } from './model/runtime-choice'
import { SessionLine, SessionShape } from './model/session-shape'
import { SessionOffNotice } from './model/session-off-notice'

interface ModelShapeProps {
  readonly sessionMode: SessionModeState
}

function ModelShape({ sessionMode }: ModelShapeProps) {
  const { agentId, agent, canEdit } = useAgentPage()
  const { form, setRuntimeField, setModelConfig } = useSettingsDraft()
  const fields = form.runtime_fields
  switch (modelTabShape(fields.runtime, sessionMode.on)) {
    case 'session':
      return (
        <SessionShape agentId={agentId} value={fields} onChange={setRuntimeField} canEdit={canEdit} savedGaps={agent.session_tool_gaps} />
      )
    case 'session-off':
      return <SessionOffNotice canEdit={canEdit} failed={sessionMode.failed} onMoveToApi={() => setRuntimeField('runtime', 'api')} />
    case 'session-unknown':
      return <SessionLine />
    default:
      return <ApiModelShape config={form.model_config} canEdit={canEdit} onChange={setModelConfig} />
  }
}

function RuntimeRow({ sessionMode }: ModelShapeProps) {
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

export default function ModelTab() {
  const sessionMode = useSessionMode()
  return (
    <div data-testid="agent-tab-model">
      <Card className="bg-secondary/30 border-border/30">
        <CardHeader>
          <CardTitle className="text-base flex items-center gap-2">
            <Bot className="h-5 w-5 text-[hsl(var(--agent))]" />
            {MODEL_TAB_TITLE}
          </CardTitle>
          <p className="text-sm text-muted-foreground">{MODEL_TAB_HINT}</p>
        </CardHeader>
        <CardContent className="space-y-6">
          <RuntimeRow sessionMode={sessionMode} />
          <ModelShape sessionMode={sessionMode} />
          <ProfileRows />
        </CardContent>
      </Card>
    </div>
  )
}
