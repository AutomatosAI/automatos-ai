'use client'

/**
 * PRD-293 US-408 — the side column of Settings → Socials: who decides whether Socials can be used, and, for the
 * operator once the install's rows are read, the reset of the install's Socials settings at its foot. The reset
 * asks first, lists every setting it changes and needs the box ticked (US-108); with nothing to change it waits.
 */
import { DangerAction } from '@/components/settings/parts/danger-action'
import type { ConfirmWords } from '@/components/settings/parts/confirm-with-tick'
import { rowsReset } from '@/components/settings/parts/rows-reset'
import { SideCard } from '@/components/settings/parts/section-frame'
import {
  RESET_ACTION, RESET_CONFIRM, RESET_CONFIRM_TITLE, RESET_NOTE, RESET_TICK, RESET_TITLE, WHO_DECIDES_OPERATOR,
  WHO_DECIDES_TITLE, WHO_DECIDES_WORKSPACE, resetIntro, resetLine,
} from './copy'
import { installRowLabel } from './install-rows'
import type { InstallSocials } from './use-install-socials'

function resetWords(changes: readonly string[]): ConfirmWords {
  return {
    title: RESET_CONFIRM_TITLE,
    intro: resetIntro(changes.length),
    changes,
    note: RESET_NOTE,
    tickLabel: RESET_TICK,
    confirmLabel: RESET_CONFIRM,
  }
}

function InstallReset({ install }: { readonly install: InstallSocials }) {
  if (install.read.state !== 'ready') return null
  const changes = rowsReset(install.read.rows).map(installRowLabel)
  return (
    <DangerAction
      title={RESET_TITLE}
      description={resetLine(changes.length)}
      actionLabel={RESET_ACTION}
      confirm={resetWords(changes)}
      onConfirm={install.reset}
      disabled={changes.length === 0}
      testId="socials-install-reset"
    />
  )
}

export interface SocialsSideProps {
  /** The install's part; null when the person is not the operator. */
  readonly install: InstallSocials | null
}

export function SocialsSide({ install }: SocialsSideProps) {
  return (
    <>
      <SideCard title={WHO_DECIDES_TITLE} testId="socials-who-decides">
        <p className="m-0 text-[13px] leading-normal text-muted-foreground">
          {install ? WHO_DECIDES_OPERATOR : WHO_DECIDES_WORKSPACE}
        </p>
      </SideCard>
      {install && <InstallReset install={install} />}
    </>
  )
}
