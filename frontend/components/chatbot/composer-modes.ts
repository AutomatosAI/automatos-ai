/**
 * PRD-315 5.2, 5.3 — the message box's modes: their names, and one line each saying what choosing it does. The menu
 * (composer-menu.tsx) and the chips of the modes that are on (composer-mode-chips.tsx) both read them here.
 */
import { Code2, FileText, Mic, Target, type LucideIcon } from 'lucide-react'

export type ModeKey = 'live' | 'code' | 'plan' | 'mission'

export interface ModeWords {
  readonly name: string
  readonly icon: LucideIcon
  /** What choosing it does while it is off. */
  readonly off: string
  /** What choosing it does while it is on. */
  readonly on: string
}

export const MODES: Readonly<Record<ModeKey, ModeWords>> = Object.freeze({
  live: {
    name: 'Live',
    icon: Mic,
    off: 'Starts a voice call with Auto. What you both say is written in this chat.',
    on: 'You are on a call with Auto. Choose it to hang up.',
  },
  code: {
    name: 'Code',
    icon: Code2,
    off: 'Opens your workspace files and a terminal. This chat stays open.',
    on: 'Your workspace files are open. Choose it to bring them to the front.',
  },
  plan: {
    name: 'Plan',
    icon: FileText,
    off: 'Auto plans with you and takes no action until you turn this off.',
    on: 'Auto is only planning. Choose it to let Auto act again.',
  },
  mission: {
    name: 'Mission',
    icon: Target,
    off: 'Leaves this chat and opens your Missions.',
    on: 'Leaves this chat and opens your Missions.',
  },
})

/** What the page says about its modes, and what choosing one does there. Live is the host voice's, not the page's. */
export interface ChatModes {
  readonly codeOn: boolean
  readonly planOn: boolean
  readonly missionOn: boolean
  readonly onCodeClick: () => void
  readonly onCodeOff: () => void
  /** Turns Plan on, or off while it is on. */
  readonly onPlanClick: () => void
  readonly onMissionClick: () => void
  readonly onMissionOff: () => void
}
