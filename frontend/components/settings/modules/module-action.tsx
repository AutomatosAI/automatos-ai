'use client'

/**
 * PRD-288 Wave 1 (US-106) — the one action a module's state offers a workspace manager (§4.5):
 *
 * | State       | Action          |
 * |-------------|-----------------|
 * | not_allowed | Ask for it      |
 * | not_present | Request install |
 * | off         | Switch on       |
 * | on          | Switch off      |
 * | read_only   | none            |
 */
import type { ModuleRow } from '@/lib/modules/types'

import { AskForIt } from './ask-for-it'
import { RequestInstall } from './request-install'
import { SwitchOff } from './switch-off'
import { SwitchOn } from './switch-on'

interface ModuleActionProps {
  readonly row: ModuleRow
  /** Hands a newly minted key's secret to the list, which shows it once. */
  readonly onKeyMinted: (secret: string) => void
}

export function ModuleAction({ row, onKeyMinted }: ModuleActionProps) {
  switch (row.state) {
    case 'not_allowed':
      return <AskForIt row={row} />
    case 'not_present':
      return <RequestInstall row={row} />
    case 'off':
      return <SwitchOn row={row} onKeyMinted={onKeyMinted} />
    case 'on':
      return <SwitchOff row={row} />
    default:
      return null
  }
}
