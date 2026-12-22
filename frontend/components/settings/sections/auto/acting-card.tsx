'use client'

/**
 * PRD-293 US-404, US-214 (PRD-268 §6.9) — acting on its own: Proactive Auto's switch for the workspace, what Auto is
 * doing here (the read's `effective_mode`), and its limits. Owners and admins change them: the switch saves at
 * once, the limits with the section's Save. An editor or a viewer reads the same switch and limits from the same
 * read (`GET /api/proactive/settings` answers every member), as text, with who can change them.
 *
 * Limits stored wrong refuse the read (409 `caps_stored_wrong`): an owner or admin is offered to put them back to
 * their defaults; a reader is told why. Any failed read offers Retry.
 */
import { Button } from '@/components/ui/button'
import { OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { SwitchRow } from '@/components/settings/parts/switch-row'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { WORKSPACE_CATEGORY, settingAnchor } from '@/components/settings/shell/settings-register'
import { refusedLine } from '@/components/proactive/use-suggestion-card'
import { useChangeProactiveSettings, useProactiveSettings } from '@/hooks/use-proactive-settings'
import { CAPS_STORED_WRONG, DEFAULT_CAPS_CHANGE } from '@/lib/proactive/settings'
import type { EffectiveMode, ProactiveSettings } from '@/lib/proactive/settings'
import { refusalOf } from '@/lib/proactive/wire'
import { AutoCard } from './auto-card'
import { CapsRows } from './caps-rows'
import {
  CAPS_INTRO, LOADING, MODE_LINES, READ_AGAIN, RESET_CAPS, WHO_CAN_CHANGE, WORKSPACE_SWITCH_HELP, WORKSPACE_SWITCH_LABEL, actingSummary,
} from './copy'

/** What Auto is doing here, or nothing: off with the switch off says nothing more; an unknown mode draws nothing. */
function modeLine(mode: EffectiveMode | null, switchedOn: boolean): string | null {
  if (mode === 'live') return MODE_LINES.live
  if (mode === 'shadow') return MODE_LINES.shadow
  return mode === 'off' && switchedOn ? MODE_LINES.offButSwitchedOn : null
}

function ResetStoredCaps() {
  const change = useChangeProactiveSettings()
  return (
    <div className="flex flex-col gap-2">
      <div className="flex">
        <Button type="button" variant="outline" className={OUTLINE_BUTTON} disabled={change.isLoading}
          onClick={() => change.mutate(DEFAULT_CAPS_CHANGE)}>
          {RESET_CAPS}
        </Button>
      </div>
      {change.isError && <p role="alert" className="m-0 text-[12.5px] text-destructive">{refusedLine(change.error)}</p>}
    </div>
  )
}

interface ReadFailureProps {
  readonly error: unknown
  readonly readOnly: boolean
  readonly onRetry: () => void
}

function ReadFailure({ error, readOnly, onRetry }: ReadFailureProps) {
  const storedWrong = refusalOf(error)?.code === CAPS_STORED_WRONG
  return (
    <div className="flex flex-col gap-2 py-4" data-testid="acting-read-failed">
      <p role="alert" className="m-0 text-[12.5px] text-destructive">{refusedLine(error)}</p>
      {storedWrong && !readOnly && <ResetStoredCaps />}
      <div className="flex">
        <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={onRetry}>{READ_AGAIN}</Button>
      </div>
    </div>
  )
}

function ActingRows({ settings, readOnly }: { readonly settings: ProactiveSettings; readonly readOnly: boolean }) {
  const change = useChangeProactiveSettings()
  const line = modeLine(settings.effective_mode, settings.enabled)
  return (
    <>
      <SwitchRow
        label={WORKSPACE_SWITCH_LABEL} help={WORKSPACE_SWITCH_HELP} checked={settings.enabled} readOnly={readOnly}
        lockedReason={readOnly ? WHO_CAN_CHANGE : undefined} testId="proactive-switch"
        id={settingAnchor(WORKSPACE_CATEGORY, 'proactive.enabled')}
        onSave={async (enabled) => { await change.mutateAsync({ enabled }) }}
      />
      {line && <p role="status" className="m-0 py-3 text-[12.5px] text-foreground" data-effective-mode={settings.effective_mode ?? undefined}>{line}</p>}
      <p className="m-0 pt-3 text-[12.5px] text-muted-foreground">{CAPS_INTRO}</p>
      <CapsRows settings={settings} readOnly={readOnly} />
    </>
  )
}

export function ActingCard({ opening, readOnly }: { readonly opening: CardOpening; readonly readOnly: boolean }) {
  const settings = useProactiveSettings()
  const data = settings.data
  const summary = data
    ? actingSummary(data.enabled, data.caps.min_interval_minutes, data.caps.max_interval_minutes, data.caps.max_model_runs_per_day)
    : undefined
  return (
    <AutoCard id="acting" opening={opening} summary={summary}>
      {data !== undefined && <ActingRows settings={data} readOnly={readOnly} />}
      {data === undefined && settings.isError && (
        <ReadFailure error={settings.error} readOnly={readOnly} onRetry={() => { void settings.refetch() }} />
      )}
      {data === undefined && !settings.isError && <p role="status" className="m-0 py-4 text-[12.5px] text-muted-foreground">{LOADING}</p>}
    </AutoCard>
  )
}
