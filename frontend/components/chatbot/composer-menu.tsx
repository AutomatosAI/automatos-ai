'use client'

/**
 * PRD-315 5.2 — the message box's first control: one "+" that attaches files and holds the modes (Live, Code, Plan,
 * Mission), so the box shows four controls before anything is opened. Each mode has one line saying what it does
 * (composer-modes.ts); a mode that is on also shows as a chip above the box (composer-mode-chips.tsx).
 *
 * Live (PRD-207 S5) runs on the host voice provider: choosing it starts Auto Live on the conversation on screen, or
 * ends the call. When Live can't start now its line says why, and choosing it still tries: the server is the truth,
 * and the call strip shows its refusal in plain words. It never waits on the page's AI label.
 */
import { useId } from 'react'
import { Check, Paperclip, Plus, type LucideIcon } from 'lucide-react'

import { TOUCH_TARGET } from '@/components/shared/fold/chips'
import { Button } from '@/components/ui/button'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu'
import { useOptionalHostVoice } from '@/components/voice/voice-provider'
import { type VoicePressOptions, useVoicePress } from '@/components/voice/voice-press'
import { cn } from '@/lib/utils'

import { MODES, type ChatModes, type ModeKey } from './composer-modes'

const LIVE_PRESS: VoicePressOptions = Object.freeze({ mode: 'live', press: 'toggle' })
const ATTACH = 'Attach files'
const ATTACH_LINE = 'Images, documents, spreadsheets or code for Auto to read.'
const ATTACH_BUSY_LINE = 'Wait until the reply or the upload is finished.'
const MENU_NAME = 'Attach files or choose a mode'

interface MenuRowProps {
  readonly icon: LucideIcon
  readonly name: string
  /** What choosing it does. */
  readonly line: string
  readonly onSelect: () => void
  /** On or off, for a row that is a switch; left out for one that opens something. */
  readonly checked?: boolean
  readonly disabled?: boolean
}

function MenuRow({ icon: Icon, name, line, onSelect, checked, disabled }: MenuRowProps) {
  const id = useId()
  const asSwitch = checked === undefined ? {} : { role: 'menuitemcheckbox', 'aria-checked': checked }
  return (
    <DropdownMenuItem
      {...asSwitch}
      disabled={disabled}
      onSelect={onSelect}
      textValue={name}
      aria-labelledby={`${id}-name`}
      aria-describedby={`${id}-line`}
      className={cn('cursor-pointer items-start gap-3 py-2', TOUCH_TARGET)}
    >
      <Icon className="mt-0.5 h-4 w-4 shrink-0 text-primary" aria-hidden="true" />
      <span className="min-w-0 flex-1">
        <span id={`${id}-name`} className="block text-sm font-medium">{name}</span>
        <span id={`${id}-line`} className="block text-xs text-muted-foreground">{line}</span>
      </span>
      {checked && <Check className="mt-0.5 h-4 w-4 shrink-0 text-primary" aria-hidden="true" />}
    </DropdownMenuItem>
  )
}

/** Live, on the host's voice. A page with no voice does not list it. */
function LiveRow() {
  const voice = useOptionalHostVoice()
  const { active, down } = useVoicePress(voice, LIVE_PRESS)
  if (!voice) return null
  const line = active ? MODES.live.on : voice.available.reason ?? MODES.live.off
  return <MenuRow icon={MODES.live.icon} name={MODES.live.name} line={line} checked={active} onSelect={down} />
}

interface ModeRowProps {
  readonly mode: Exclude<ModeKey, 'live'>
  readonly on: boolean
  readonly onSelect: () => void
  readonly isSwitch?: boolean
}

function ModeRow({ mode, on, onSelect, isSwitch = false }: ModeRowProps) {
  const { icon, name, on: onLine, off } = MODES[mode]
  return <MenuRow icon={icon} name={name} line={on ? onLine : off} checked={isSwitch ? on : undefined} onSelect={onSelect} />
}

export interface ComposerMenuProps {
  /** Opens the file picker. */
  readonly onAttach: () => void
  /** A reply streams or a file uploads: attaching waits, the modes don't. */
  readonly attachDisabled: boolean
  /** The page's modes; without them the menu only attaches files. */
  readonly modes?: ChatModes
}

export function ComposerMenu({ onAttach, attachDisabled, modes }: ComposerMenuProps) {
  const name = modes ? MENU_NAME : ATTACH
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          type="button"
          variant="ghost"
          size="icon"
          aria-label={name}
          title={name}
          className={cn(
            'h-9 w-9 shrink-0 rounded-full p-0 text-muted-foreground hover:text-foreground',
            '[@media(pointer:coarse)]:h-11 [@media(pointer:coarse)]:w-11',
          )}
        >
          <Plus className="h-5 w-5" aria-hidden="true" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        side="top"
        align="start"
        className="max-h-[min(70vh,var(--radix-dropdown-menu-content-available-height))] w-[min(340px,calc(100vw-16px))] overflow-y-auto"
      >
        <MenuRow
          icon={Paperclip}
          name={ATTACH}
          line={attachDisabled ? ATTACH_BUSY_LINE : ATTACH_LINE}
          disabled={attachDisabled}
          onSelect={onAttach}
        />
        {modes && (
          <>
            <DropdownMenuSeparator />
            <LiveRow />
            <ModeRow mode="code" on={modes.codeOn} onSelect={modes.onCodeClick} />
            <ModeRow mode="plan" on={modes.planOn} onSelect={modes.onPlanClick} isSwitch />
            <ModeRow mode="mission" on={modes.missionOn} onSelect={modes.onMissionClick} />
          </>
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
