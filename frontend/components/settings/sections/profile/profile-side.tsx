'use client'

/**
 * PRD-293 US-403 — the side column of Settings → Profile: the workspace's ID with a button that copies it (for a
 * report of an issue), and the edition this install runs with the version its API reports (PRD-279; §4.2 "the
 * version line stays"). Neither takes part in Save.
 *
 * The version is `version` in GET /api/system/health's answer, read once under the key About reads it by; until
 * the API has answered with a version of a release's or a build's form, only the edition is shown, so a failed
 * read never puts a made-up version on the page.
 */
import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Check, Copy } from 'lucide-react'

import { EDITION_LABELS, reportedVersion } from '@/lib/settings/install-version'
import { OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { SideCard } from '@/components/settings/parts/section-frame'
import { Button } from '@/components/ui/button'
import { useWorkspace } from '@/components/workspace-provider'
import { systemConfigQueryKeys } from '@/hooks/use-system-config-api'
import { apiClient } from '@/lib/api-client'
import type { AuthEdition } from '@/lib/auth-edition'
import {
  COPIED, COPY, COPY_WORKSPACE_ID, INSTALL_TITLE, NO_WORKSPACE, WORKSPACE_ID_LINE, WORKSPACE_ID_LOADING,
  WORKSPACE_ID_TITLE, installLine,
} from './copy'

const COPIED_SHOWN_MS = 2_000

function CopyIdButton({ value }: { readonly value: string | null }) {
  const [copied, setCopied] = useState(false)
  const copy = async () => {
    if (!value) return
    try {
      await navigator.clipboard.writeText(value)
      setCopied(true)
      setTimeout(() => setCopied(false), COPIED_SHOWN_MS)
    } catch (error) {
      console.warn('[settings] the clipboard refused the copy', error)
      setCopied(false)
    }
  }
  const Icon = copied ? Check : Copy
  return (
    <Button type="button" variant="outline" size="sm" className={OUTLINE_BUTTON} disabled={!value}
      aria-label={COPY_WORKSPACE_ID} onClick={() => { void copy() }}>
      <Icon className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />
      {copied ? COPIED : COPY}
    </Button>
  )
}

/** The open workspace's ID, from the workspace the app has already read. */
export function WorkspaceIdCard() {
  const { workspace, isLoading } = useWorkspace()
  const id = workspace?.id ?? null
  const shown = isLoading ? WORKSPACE_ID_LOADING : id ?? NO_WORKSPACE
  return (
    <SideCard title={WORKSPACE_ID_TITLE} testId="profile-workspace-id">
      <code data-testid="profile-workspace-id-value"
        className="break-all rounded bg-muted px-3 py-2 font-mono text-xs text-foreground">
        {shown}
      </code>
      <div className="flex"><CopyIdButton value={isLoading ? null : id} /></div>
      <p className="m-0 text-[12.5px] leading-normal text-muted-foreground">{WORKSPACE_ID_LINE}</p>
    </SideCard>
  )
}

/** "<Edition> · version <v>": the edition at once, the version once the API has reported it. */
export function InstallFactsCard({ edition }: { readonly edition: AuthEdition }) {
  const health = useQuery({
    queryKey: systemConfigQueryKeys.health,
    queryFn: () => apiClient.getSystemHealth(),
    refetchOnWindowFocus: false,
  })
  return (
    <SideCard title={INSTALL_TITLE} testId="profile-install">
      <p className="m-0 text-[13px] leading-normal text-foreground" data-testid="install-version">
        {installLine(EDITION_LABELS[edition], reportedVersion(health.data))}
      </p>
    </SideCard>
  )
}
