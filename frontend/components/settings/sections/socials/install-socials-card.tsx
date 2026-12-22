'use client'

/**
 * PRD-293 US-408, §4.9 — the operator's card on Settings → Socials, "For the whole install": the install's
 * Socials switch, saved at once. Drawn only for the operator. Its read is its own: while it is out the card says
 * so; when it failed the card says so, with Retry, and the workspace's card above stays as it is; when the
 * install's row has not been seeded the card says how to add it.
 */
import { InstallCard } from '@/components/settings/parts/settings-card'
import { SwitchRow } from '@/components/settings/parts/switch-row'
import { settingAnchor } from '@/components/settings/shell/settings-register'
import { LoadFailed } from '@/components/shared/page/page-parts'
import {
  INSTALL_CARD_LINE, INSTALL_CARD_TITLE, INSTALL_LOADING, INSTALL_READ_FAILED, INSTALL_ROW_MISSING,
  INSTALL_SWITCH_HELP, INSTALL_SWITCH_LABEL,
} from './copy'
import { SOCIALS_CATEGORY, SOCIALS_ENABLED_KEY, enabledRow, isOn } from './install-rows'
import type { InstallSocials } from './use-install-socials'

const NOTE_CLASS = 'm-0 py-4 text-[13px] leading-normal text-muted-foreground'

function InstallRows({ install }: { readonly install: InstallSocials }) {
  const { read } = install
  if (read.state === 'loading') {
    return <p role="status" className={NOTE_CLASS} data-testid="socials-install-loading">{INSTALL_LOADING}</p>
  }
  if (read.state === 'failed') {
    return (
      <div className="py-4">
        <LoadFailed message={INSTALL_READ_FAILED} onRetry={read.retry} testId="socials-install-failed" />
      </div>
    )
  }
  const row = enabledRow(read.rows)
  if (!row) return <p className={NOTE_CLASS} data-testid="socials-install-missing">{INSTALL_ROW_MISSING}</p>
  return (
    <SwitchRow
      label={INSTALL_SWITCH_LABEL}
      help={INSTALL_SWITCH_HELP}
      checked={isOn(row)}
      onSave={install.saveSwitch}
      testId="socials-install-switch"
      id={settingAnchor(SOCIALS_CATEGORY, SOCIALS_ENABLED_KEY)}
    />
  )
}

export function InstallSocialsCard({ install }: { readonly install: InstallSocials }) {
  return (
    <InstallCard alwaysOpen title={INSTALL_CARD_TITLE} description={INSTALL_CARD_LINE} testId="socials-install-card">
      <InstallRows install={install} />
    </InstallCard>
  )
}
