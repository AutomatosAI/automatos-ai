'use client'

/**
 * PRD-293 US-409 — a site's cart-idle pop-up: the switch saves at once; the idle threshold and the greeting are
 * saved with the section's Save. A site whose type sends no cart events says so instead. Read-only, each value
 * is text.
 */
import { SettingRow } from '@/components/settings/parts/setting-row'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { SwitchRow } from '@/components/settings/parts/switch-row'
import { Input } from '@/components/ui/input'
import type { Site } from '@/lib/sites/types'
import {
  CART_IDLE_LINE, CART_IDLE_SWITCH, CART_IDLE_TITLE, GREETING_HELP, GREETING_LABEL, GREETING_PROBLEM, IDLE_LABEL,
  idleHelp, idleProblem, noCartEvents,
} from './copy'
import { IDLE_MAX, IDLE_MIN, cartIdleOf, cartIdleToSave, greetingGiven, idleInRange } from './site-model'
import type { CartIdleEdits } from './site-model'

const INPUT_CLASS = 'h-9 w-[220px] rounded-lg'
const NUMBER_CLASS = 'h-9 w-[120px] rounded-lg'

function Problem({ text }: { readonly text: string }) {
  return <p role="alert" className="m-0 text-[12.5px] leading-normal text-destructive">{text}</p>
}

export interface CartIdleCardProps {
  readonly site: Site
  readonly edits: CartIdleEdits | undefined
  readonly readOnly: boolean
  readonly onEdit: (patch: CartIdleEdits) => void
  /** Saves the switch at once; rejects when refused. */
  readonly onSaveEnabled: (enabled: boolean) => Promise<void>
}

export function CartIdleCard({ site, edits, readOnly, onEdit, onSaveEnabled }: CartIdleCardProps) {
  if (!site.capabilities.has_cart) {
    return (
      <SettingsCard alwaysOpen title={CART_IDLE_TITLE} testId="cart-idle-card">
        <p className="m-0 py-4 text-sm text-muted-foreground">{noCartEvents(site.type)}</p>
      </SettingsCard>
    )
  }
  const saved = cartIdleOf(site)
  const shown = cartIdleToSave(site, edits ?? {})
  return (
    <SettingsCard alwaysOpen title={CART_IDLE_TITLE} description={CART_IDLE_LINE} unsaved={edits !== undefined} testId="cart-idle-card">
      <SwitchRow label={CART_IDLE_SWITCH} checked={saved.enabled} readOnly={readOnly} onSave={onSaveEnabled} testId="cart-idle-enabled" />
      <SettingRow
        label={IDLE_LABEL} help={idleHelp(IDLE_MIN, IDLE_MAX)} readOnly={readOnly} value={String(saved.idle_seconds)}
        testId="cart-idle-seconds"
        control={(ids) => (
          <Input id={ids.controlId} type="number" min={IDLE_MIN} max={IDLE_MAX} className={NUMBER_CLASS}
            value={shown.idle_seconds} aria-invalid={!idleInRange(shown.idle_seconds)} aria-describedby={ids.helpId}
            onChange={(event) => onEdit({ idle_seconds: Number(event.target.value) })} />
        )}
      >
        {!readOnly && !idleInRange(shown.idle_seconds) && <Problem text={idleProblem(IDLE_MIN, IDLE_MAX)} />}
      </SettingRow>
      <SettingRow
        label={GREETING_LABEL} help={GREETING_HELP} readOnly={readOnly} value={saved.greeting} testId="cart-idle-greeting"
        control={(ids) => (
          <Input id={ids.controlId} className={INPUT_CLASS} value={shown.greeting} aria-invalid={!greetingGiven(shown.greeting)}
            aria-describedby={ids.helpId} onChange={(event) => onEdit({ greeting: event.target.value })} />
        )}
      >
        {!readOnly && !greetingGiven(shown.greeting) && <Problem text={GREETING_PROBLEM} />}
      </SettingRow>
    </SettingsCard>
  )
}
