'use client'

/**
 * #942 — the session-tool part of a session agent's Model tab: the workspace gaps first (the thing to
 * read before switching), then the group picker.
 *
 * The owner's edit rides the page's settings form as `cli_session_tool_groups` (undefined until they
 * change a box), so the page's Save sends `configuration.session_tool_groups` only when they did and an
 * untouched agent keeps "absent = every group".
 *
 * PRD-291 US-108: a viewer reads the gaps without their one-click fix, and each group as On or Off.
 */

import type { SessionToolGapEntry, SessionToolGroups } from '@/types/session-tools'
import type { RuntimeFields, SessionTool } from './runtime-section'
import { SessionCapabilityGaps } from './session-capability-gaps'
import { SessionToolGroupsPicker } from './session-tool-groups'
import { alwaysOnTools, toggleGroup, workspaceGaps } from './session-tool-groups-model'
import type { SessionToolPreview } from './use-session-tool-preview'

const GROUPS_TITLE = 'Session tools'
const GROUP_ON = 'On'
const GROUP_OFF = 'Off'

interface SessionToolsPanelProps {
  preview: SessionToolPreview
  value: RuntimeFields
  onChange: (field: 'cli_session_tool_groups', value: string[]) => void
  /** the session-mode settings' tool list (`GET /api/v1/cli-hosts/settings`) */
  sessionTools: SessionTool[]
  /** the saved agent's gaps, from the caller's own fetch, while the preview has not answered */
  savedGaps?: readonly SessionToolGapEntry[] | null
  /** false for a viewer: nothing can be ticked or turned on */
  canEdit?: boolean
}

/** A viewer's view of the groups: each one On or Off, nothing to press. */
function SessionToolGroupsReadOnly({ groups, selection }: { groups: SessionToolGroups; selection: string[] }) {
  return (
    <div className="space-y-2 rounded-md border border-dashed border-border p-3 text-xs" data-testid="session-tool-groups-read-only">
      <p className="font-medium text-foreground">{GROUPS_TITLE}</p>
      <ul className="space-y-1">
        {groups.available.map((group) => (
          <li key={group.id} className="flex justify-between gap-2">
            <span className="text-foreground">{group.label}</span>
            <span className="text-muted-foreground">{selection.includes(group.id) ? GROUP_ON : GROUP_OFF}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}

export function SessionToolsPanel({ preview, value, onChange, sessionTools, savedGaps, canEdit = true }: SessionToolsPanelProps) {
  const { groups } = preview
  const touched = value.cli_session_tool_groups !== undefined
  const selection = value.cli_session_tool_groups ?? groups?.enabled ?? []
  const gaps = workspaceGaps(preview.gaps ?? savedGaps)
  const setGroup = (id: string, on: boolean) => {
    if (groups && canEdit) onChange('cli_session_tool_groups', toggleGroup(groups, selection, id, on))
  }
  // A viewer gets no fix button: the gaps component offers none without groups.
  const fixGroups = canEdit ? groups : null
  return (
    <>
      <SessionCapabilityGaps gaps={gaps} groups={fixGroups} selection={selection} onEnable={(id) => setGroup(id, true)} />
      {groups && !canEdit && <SessionToolGroupsReadOnly groups={groups} selection={selection} />}
      {groups && canEdit && (
        <SessionToolGroupsPicker
          groups={groups}
          selection={selection}
          touched={touched}
          alwaysOn={alwaysOnTools(sessionTools.map((t) => t.name), groups)}
          onToggle={setGroup}
        />
      )}
    </>
  )
}

export default SessionToolsPanel
