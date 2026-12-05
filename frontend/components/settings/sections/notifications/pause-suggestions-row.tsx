'use client'

/**
 * PRD-268 §6.9, PRD-293 §4.2 — "Pause suggestions", the signed-in person's own, for every role: GET and PUT
 * /api/proactive/me `{paused}`. It is a switch, so it saves at once, outside the section's Save, and says "Saved"
 * for a moment. It moves at once and goes back, with the server's sentence, when the server refuses. A paused person
 * gets no suggestions and no suggestion notifications; the brief still comes unless the digest is off.
 *
 * Its read is its own, not the section's first read: when it fails, this card says so and the events still work.
 */
import { refusedLine } from '@/components/proactive/use-suggestion-card'
import { OFF, ON } from '@/components/settings/parts/parts-copy'
import { RefusedLine, SavedWord } from '@/components/settings/parts/save-status'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { useInstantSave } from '@/components/settings/parts/use-instant-save'
import { Switch } from '@/components/ui/switch'
import { useChangeMyProactiveSettings, useMyProactiveSettings } from '@/hooks/use-proactive-settings'
import { PAUSE_LABEL, PAUSE_LINE, PAUSE_LOADING, SUGGESTIONS_LINE, SUGGESTIONS_TITLE } from './copy'

/** Why the switch's own read failed (the server's sentence when it gave one), or nothing. */
function ReadFailedLine({ error }: { readonly error: unknown }) {
  const line = error ? refusedLine(error) : null
  if (line === null) return null
  return <p role="alert" className="m-0 text-[12.5px] leading-normal text-destructive">{line}</p>
}

function PauseSuggestionsRow({ readOnly }: { readonly readOnly: boolean }) {
  const mine = useMyProactiveSettings()
  const change = useChangeMyProactiveSettings()
  const save = useInstantSave()
  if (mine.data === undefined) {
    if (mine.isError) return <ReadFailedLine error={mine.error} />
    return <p role="status" className="m-0 py-4 text-[12.5px] text-muted-foreground">{PAUSE_LOADING}</p>
  }
  const paused = mine.data.paused
  const pause = (next: boolean) => { void save.run(async () => { await change.mutateAsync({ paused: next }) }) }
  return (
    <SettingRow
      label={PAUSE_LABEL} help={PAUSE_LINE} readOnly={readOnly} value={paused ? ON : OFF} testId="pause-suggestions"
      control={(ids) => (
        <>
          <SavedWord save={save} />
          <span className="min-w-[22px] text-right text-[12.5px] font-medium text-foreground">{paused ? ON : OFF}</span>
          <Switch
            id={ids.controlId} aria-describedby={ids.helpId} checked={paused} onCheckedChange={pause}
            disabled={change.isLoading} className="data-[state=checked]:bg-success"
          />
        </>
      )}
    >
      <RefusedLine save={save} />
    </SettingRow>
  )
}

/** The card the switch sits in, in the main column. */
export function SuggestionsCard({ readOnly }: { readonly readOnly: boolean }) {
  return (
    <SettingsCard alwaysOpen title={SUGGESTIONS_TITLE} description={SUGGESTIONS_LINE} testId="notification-suggestions">
      <PauseSuggestionsRow readOnly={readOnly} />
    </SettingsCard>
  )
}
