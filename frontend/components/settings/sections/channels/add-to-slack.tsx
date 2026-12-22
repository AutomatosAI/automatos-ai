'use client'

/**
 * PRD-314: the Add to Slack button, for a workspace manager, where the server says this install has the shared
 * Slack app (`one_click`). It asks for Slack's address, confirming it is them when the server wants that, and
 * sends the browser there. A refusal is said under the button.
 */
import { useState } from 'react'
import { Loader2 } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { PART_BUTTON } from '@/components/settings/parts/chips'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { themeErrorMessage, useStepUp } from '@/lib/theme-host/api'

import { ADD_TO_SLACK, ADD_TO_SLACK_LINE, ADD_TO_SLACK_READS, OPENING_SLACK, startSlackConnect } from './slack-connect'

export function AddToSlack() {
  const start = useStepUp(startSlackConnect)
  const [opening, setOpening] = useState(false)
  const [refusal, setRefusal] = useState<string | null>(null)

  const open = async () => {
    setOpening(true)
    setRefusal(null)
    try {
      const { authorize_url: address } = await start()
      window.location.assign(address)
    } catch (error) {
      setRefusal(themeErrorMessage(error))
      setOpening(false)
    }
  }

  return (
    <div className="flex flex-col gap-1.5">
      <Button type="button" className={PART_BUTTON} disabled={opening} onClick={() => { void open() }}>
        {opening && <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />}
        {opening ? OPENING_SLACK : ADD_TO_SLACK}
      </Button>
      {refusal && <p role="alert" className="m-0 max-w-[36ch] text-[12.5px] text-destructive">{refusal}</p>}
    </div>
  )
}

/** The button with what it does, above the form for a person's own Slack app. */
export function AddToSlackCard() {
  return (
    <SettingsCard alwaysOpen title={ADD_TO_SLACK} description={ADD_TO_SLACK_LINE} testId="add-to-slack-card">
      <div className="flex flex-col gap-3 py-4">
        <p className="m-0 text-[13px] leading-normal text-muted-foreground">{ADD_TO_SLACK_READS}</p>
        <div className="flex"><AddToSlack /></div>
      </div>
    </SettingsCard>
  )
}
