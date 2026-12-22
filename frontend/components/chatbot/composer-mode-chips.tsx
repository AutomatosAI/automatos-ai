'use client'

/**
 * PRD-315 5.2 — the modes that are on, as chips above the message box, so nobody is in a mode without knowing. A chip
 * is the way out: pressing it turns its mode off and gives the box the focus back. Live has no chip of its own: the
 * call strip (components/voice/LiveVoiceMode.tsx) stands above the box for the whole call, with its End button.
 */
import { X } from 'lucide-react'

import { FOCUS_RING, TOUCH_TARGET } from '@/components/shared/fold/chips'
import { cn } from '@/lib/utils'

import { MODES, type ChatModes, type ModeKey } from './composer-modes'

interface ModeOn {
  readonly key: ModeKey
  readonly turnOff: () => void
}

function modesOn(modes: ChatModes): ModeOn[] {
  const all = [
    { key: 'code', on: modes.codeOn, turnOff: modes.onCodeOff },
    { key: 'plan', on: modes.planOn, turnOff: modes.onPlanClick },
    { key: 'mission', on: modes.missionOn, turnOff: modes.onMissionOff },
  ] as const
  return all.filter((mode) => mode.on)
}

export interface ModeChipsProps {
  readonly modes?: ChatModes
  /** The box takes the focus back once a chip is gone. */
  readonly onTurnedOff: () => void
}

export function ModeChips({ modes, onTurnedOff }: ModeChipsProps) {
  const on = modes ? modesOn(modes) : []
  if (on.length === 0) return null
  return (
    <div className="mb-2 flex flex-wrap gap-2">
      {on.map(({ key, turnOff }) => {
        const { icon: Icon, name } = MODES[key]
        return (
          <button
            key={key}
            type="button"
            data-testid={`mode-chip-${key}`}
            aria-label={`${name} is on, turn it off`}
            onClick={() => {
              turnOff()
              onTurnedOff()
            }}
            className={cn(
              'inline-flex min-h-[28px] items-center gap-1.5 rounded-full border border-primary/40 bg-primary/10 px-2.5 text-xs font-medium text-foreground transition-colors hover:bg-primary/20',
              FOCUS_RING,
              TOUCH_TARGET,
            )}
          >
            <Icon className="h-3.5 w-3.5 text-primary" aria-hidden="true" />
            <span>{name} is on</span>
            <X className="h-3.5 w-3.5 text-muted-foreground" aria-hidden="true" />
          </button>
        )
      })}
    </div>
  )
}
