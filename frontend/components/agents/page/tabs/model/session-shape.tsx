'use client'

/**
 * PRD-291 §4.4 — the Model tab of a session agent, while session mode is on: the line "This agent runs as a
 * session on your machine. Its model is set there.", then CLI and Model (optional) and the workspace folder
 * group. No API model setting is drawn (D18): Temperature, Max output tokens and the three Advanced values
 * are left in the model_config untouched, and are there again when the agent goes back to an API model.
 *
 * §4.9a: this is the main column, what the person edits (where the session runs and on which CLI). The
 * session tools, a list ticked once with lines to read beside it, are the side column's
 * (`session-tools-section.tsx`), on the same settings form.
 *
 * Every field writes to the page's settings form (`setRuntimeField`); the page's Save sends them. The reads
 * here (the host registry, the folder check) are session reads, which answer 404 while session mode is off,
 * so the tab mounts this only while it is on.
 */
import { SESSION_AGENT_MODEL_LINE } from '@/components/agents/agent-model-field'
import { useCliAvailability, type RuntimeFields } from '@/components/agents/runtime-section'
import { READABLE_CLASS } from '@/components/shared/page/columns'
import { CliFields } from './cli-fields'
import type { SetRuntimeField } from './model-tab-model'
import { WorkspaceFolderField } from './workspace-folder-field'

/** The session line, which every session shape opens with. */
export function SessionLine() {
  return (
    <p className={`text-sm text-muted-foreground ${READABLE_CLASS}`} data-testid="agent-model-session">
      {SESSION_AGENT_MODEL_LINE}
    </p>
  )
}

export interface SessionShapeProps {
  readonly value: RuntimeFields
  readonly onChange: SetRuntimeField
  readonly canEdit: boolean
}

export function SessionShape({ value, onChange, canEdit }: SessionShapeProps) {
  const availability = useCliAvailability(true)
  return (
    <section className="space-y-4" data-testid="model-shape-session">
      <SessionLine />
      <CliFields value={value} onChange={onChange} canEdit={canEdit} availability={availability} />
      <WorkspaceFolderField value={value} onChange={onChange} canEdit={canEdit} />
    </section>
  )
}
