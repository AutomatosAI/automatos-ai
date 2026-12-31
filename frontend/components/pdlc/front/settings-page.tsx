'use client'

import { useCallback, useEffect, useState } from 'react'

import { LoadFailedNote, LoadingState } from '@/components/shared'
import {
  getPdlcApprovalPolicy,
  getPdlcGithubLink,
  type PdlcApprovalPolicy,
  type PdlcGithubLinkResponse,
} from '@/lib/api/pdlc'
import { errorText } from '@/lib/error-text'
import { useCanManagePdlc } from '../pdlc-change-proof-helpers'
import { PdlcSettingsPanel } from '../pdlc-settings-panel'
import { FrontHeader } from '@/components/pdlc/front/front-header'
import { FrontColumn } from './front-parts'
import { useLoaded } from './use-loaded'

interface Settings {
  readonly policy: PdlcApprovalPolicy
  readonly link: PdlcGithubLinkResponse | null
  /** Why the GitHub name can't be set from this browser, when it can't. */
  readonly linkUnavailable: string | null
}

/** A browser the person hasn't paired is refused their GitHub name (403). The rest of the page still works. */
async function githubLink(): Promise<Pick<Settings, 'link' | 'linkUnavailable'>> {
  try {
    return { link: await getPdlcGithubLink(), linkUnavailable: null }
  } catch (err) {
    if ((err as { status?: number } | null)?.status !== 403) throw err
    return { link: null, linkUnavailable: errorText(err, 'Pair this browser to link your GitHub account.').message }
  }
}

async function loadSettings(): Promise<Settings> {
  const [policy, link] = await Promise.all([getPdlcApprovalPolicy(), githubLink()])
  return { policy, ...link }
}

/** `/pdlc/settings`: who has to approve a change, and the name you use on GitHub. */
export function PdlcSettingsPage() {
  const canManage = useCanManagePdlc()
  const load = useCallback(loadSettings, [])
  const { data, error, loading, reload } = useLoaded(load, 'Could not load these settings.')
  const [settings, setSettings] = useState<Settings | null>(null)
  useEffect(() => setSettings(data), [data])

  return (
    <FrontColumn>
      <FrontHeader back title="Who approves" lede="Who has to approve a change before it goes live, and the name you use on GitHub." />
      <LoadFailedNote error={error} loading={loading} onRetry={() => void reload()} />
      {!settings && loading && <LoadingState label="Loading these settings" />}
      {settings && (
        <PdlcSettingsPanel
          policy={settings.policy}
          githubLink={settings.link}
          githubLinkUnavailable={settings.linkUnavailable}
          canManage={canManage}
          onPolicyChange={(policy) => setSettings({ ...settings, policy })}
          onGithubLinkChange={(link) => setSettings({ ...settings, link })}
        />
      )}
    </FrontColumn>
  )
}
