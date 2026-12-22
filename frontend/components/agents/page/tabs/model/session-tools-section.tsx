'use client'

/**
 * PRD-245 S1.5, #942 — a session agent's tools, moved from the Runtime section: the workspace gaps and the
 * group picker (`session-tools-panel.tsx`), the Automatos tools a session may call when the backend has no
 * groups to pick, and one line for each skill of this agent that a session works differently on (the
 * warning tone when the skill calls a tool a session cannot use, PRD-256 F430).
 *
 * PRD-291 §4.9a: the Model tab's side column for a session agent (a list ticked once, and lines to read),
 * beside the main column's CLI and folder. Its picks ride the same settings form, saved by the page's Save.
 * The reads behind it (`/api/v1/cli-hosts/settings`, the agent's tool preview) are made by the Model tab
 * (`useSessionToolReads`), only while session mode is on, so the tab can tell whether the side has anything
 * to draw; this section draws what they answered, with a line while they load and one when the saved
 * agent's read failed.
 */
import { GAP_NOTE_CLASS, GAP_WARNING_CLASS, sessionGapLines, type RuntimeFields, type SessionTool } from '@/components/agents/runtime-section'
import { SessionToolsPanel } from '@/components/agents/session-tools-panel'
import type { SessionToolGapEntry } from '@/types/session-tools'
import { SESSION_TOOLS_FAILED, SESSION_TOOLS_LABEL, SESSION_TOOLS_LOADING } from './model-copy'
import type { SessionSide, SetRuntimeField } from './model-tab-model'
import type { SessionToolReads } from './use-session-reads'

function SessionToolsLine({ tools }: { tools: SessionTool[] }) {
  return (
    <p className="text-xs text-muted-foreground" data-testid="session-tools">
      {SESSION_TOOLS_LABEL}{' '}
      {tools.map((tool, index) => (
        <span key={tool.name}>
          {index > 0 ? ', ' : ''}
          <code className="rounded bg-muted/50 px-1 py-0.5 font-mono" title={tool.description || undefined}>
            {tool.name}
          </code>
        </span>
      ))}
    </p>
  )
}

function SkillGapLines({ gaps }: { gaps: readonly SessionToolGapEntry[] | null }) {
  const lines = sessionGapLines(gaps)
  if (!lines.length) return null
  return (
    <div className="space-y-1" data-testid="session-tool-gaps">
      {lines.map(({ line, cannotUse }, index) => (
        <p key={`${index}-${line}`} className={cannotUse ? GAP_WARNING_CLASS : GAP_NOTE_CLASS} data-tone={cannotUse ? 'warning' : 'note'}>
          {line}
        </p>
      ))}
    </div>
  )
}

/** The line while the reads are out, or when the saved agent's read failed; nothing otherwise. */
function ReadStateLine({ state }: { state: SessionSide }) {
  if (state === 'loading') {
    return <p className="text-xs text-muted-foreground" data-testid="session-tools-loading">{SESSION_TOOLS_LOADING}</p>
  }
  if (state === 'failed') {
    return <p className="text-xs text-[hsl(var(--warning))]" data-testid="session-tools-failed">{SESSION_TOOLS_FAILED}</p>
  }
  return null
}

export interface SessionToolsSectionProps {
  readonly value: RuntimeFields
  readonly onChange: SetRuntimeField
  readonly canEdit: boolean
  /** The saved agent's `session_tool_gaps`, from the page's read of the agent. */
  readonly savedGaps: readonly SessionToolGapEntry[] | null
  /** The Model tab's two reads (`useSessionToolReads`). */
  readonly reads: SessionToolReads
  /** Where they stand (`sessionSideOf`); the tab draws no section for `nothing`. */
  readonly state: SessionSide
}

export function SessionToolsSection({ value, onChange, canEdit, savedGaps, reads, state }: SessionToolsSectionProps) {
  const { preview, sessionTools } = reads
  return (
    <div className="space-y-3" data-testid="session-tools-section">
      <ReadStateLine state={state} />
      <SessionToolsPanel
        preview={preview}
        value={value}
        onChange={onChange}
        sessionTools={sessionTools.tools}
        savedGaps={savedGaps}
        canEdit={canEdit}
      />
      {!preview.groups && sessionTools.tools.length > 0 && <SessionToolsLine tools={sessionTools.tools} />}
      <SkillGapLines gaps={savedGaps} />
    </div>
  )
}
