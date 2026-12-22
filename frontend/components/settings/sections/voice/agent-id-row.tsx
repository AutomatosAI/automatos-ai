'use client'

/**
 * PRD-293 US-408 — the agent id on the operator's card: not a secret, so its value is shown in a text field and
 * saved with the section's one Save (the frame's Save bar and leave question). A changed value is a change, and so
 * is any value typed while the agent id is not set here, even the one shown (D24): saved, it reads "Set here".
 * Save sends the agent id alone, a refusal keeps the edit, Discard puts the saved value back.
 */
import { useState } from 'react'

import { FOCUS_RING, TOUCH_TARGET } from '@/components/settings/parts/chips'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { settingAnchor } from '@/components/settings/shell/settings-register'
import { useDraftPart } from '@/components/shared/page/draft/draft-registry'
import { cn } from '@/lib/utils'
import { AGENT_ID_HELP, AGENT_ID_LABEL, INSTALL_AREA_ID, lastSetLine } from './copy'
import { AGENT_ID_KEY, VOICE_CATEGORY } from './install-rows'

const AGENT_ID_PART_ID = 'voice-agent-id'
const INPUT_CLASS =
  'h-9 w-[220px] max-w-full rounded-lg border border-input bg-card px-2.5 font-mono text-[13.5px] text-foreground'

export interface AgentIdRowProps {
  /** The agent id as read; empty when none is saved. */
  readonly saved: string
  /** The agent id is set here (not the default or the environment's). */
  readonly setHere: boolean
  readonly setAt: string | null
  readonly setBy: string | null
  /** Saves the agent id; rejects when refused. */
  readonly onSave: (value: string) => Promise<void>
}

export function AgentIdRow({ saved, setHere, setAt, setBy, onSave }: AgentIdRowProps) {
  /** The text typed since the last save; null when nothing was typed. */
  const [typed, setTyped] = useState<string | null>(null)
  const dirty = typed !== null && (typed.trim() !== saved || (!setHere && typed.trim() !== ''))
  useDraftPart({
    id: AGENT_ID_PART_ID,
    area: INSTALL_AREA_ID,
    label: AGENT_ID_LABEL,
    dirty,
    save: async () => {
      if (typed === null) return
      const sent = typed
      await onSave(sent.trim())
      setTyped((now) => (now === sent ? null : now))
    },
    discard: () => setTyped(null),
  })
  const when = lastSetLine(setAt, setBy)
  return (
    <SettingRow
      label={AGENT_ID_LABEL}
      help={when ? <>{AGENT_ID_HELP} <span className="block">{when}</span></> : AGENT_ID_HELP}
      testId="voice-agent-id"
      id={settingAnchor(VOICE_CATEGORY, AGENT_ID_KEY)}
      control={(ids) => (
        <input
          id={ids.controlId}
          type="text"
          autoComplete="off"
          spellCheck={false}
          aria-describedby={ids.helpId}
          value={typed ?? saved}
          onChange={(event) => setTyped(event.target.value)}
          className={cn(INPUT_CLASS, FOCUS_RING, TOUCH_TARGET)}
        />
      )}
    />
  )
}
