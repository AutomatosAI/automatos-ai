'use client'

/**
 * PRD-270 US-270-05b (§5.5, K18), PRD-293 US-411 — what Cloud sync draws from the Sync's status: in the main column,
 * where this install syncs from (the URL in use, read-only), what it holds from Automatos Cloud, and how to turn it
 * off; in the side column, the last Sync (its success, check, error and counts) and Sync now (the Marketplace
 * header's mutation and toast, hooks/use-cloud-sync.ts). The server's text renders as text. Off, it says so plainly
 * and offers no Sync now.
 */
import { Loader2, RefreshCw } from 'lucide-react'

import {
  CLOUD_LEDE, CLOUD_LEDE_THEMES_ONLY, CLOUD_TITLE, NOT_SYNCED_YET, SYNC_NOW, SYNC_OFF, TURN_OFF, TURN_OFF_ENTERPRISE,
  countsLine, itemsHeldLine,
} from '@/components/marketplace/cloud/copy'
import { OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { SideCard } from '@/components/settings/parts/section-frame'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import { Button } from '@/components/ui/button'
import { useCloudSync } from '@/hooks/use-cloud-sync'
import { isEnterprise } from '@/lib/edition-name'
import { formatRelative } from '@/lib/format-relative'
import type { CloudSyncStatus } from '@/lib/marketplace/cloud-sync'
import {
  COUNTS_LABEL, ITEMS_LABEL, LAST_CHECK_LABEL, LAST_ERROR_LABEL, LAST_SUCCESS_LABEL, LAST_SYNC_TITLE, NO_ERROR, NO_URL,
  THEMES_LABEL, URL_LABEL,
} from './copy'

interface SourceCardProps {
  readonly status: CloudSyncStatus
  /** A Sync also brings agents, Playbooks, packages and plugins. */
  readonly bringsItems: boolean
}

/** Where this install syncs from and what it holds; off, the plain sentence alone. */
export function SyncSourceCard({ status, bringsItems }: SourceCardProps) {
  const lede = bringsItems ? CLOUD_LEDE : CLOUD_LEDE_THEMES_ONLY
  if (!status.enabled) {
    return (
      <SettingsCard alwaysOpen title={CLOUD_TITLE} description={lede} testId="automatos-cloud">
        <p className="m-0 py-4 text-[13px] text-muted-foreground" data-testid="automatos-cloud-off">{SYNC_OFF}</p>
      </SettingsCard>
    )
  }
  return (
    <SettingsCard alwaysOpen title={CLOUD_TITLE} description={lede} testId="automatos-cloud">
      <SettingRow label={URL_LABEL} readOnly value={status.cloudUrl ?? NO_URL} testId="automatos-cloud-url" />
      <SettingRow label={THEMES_LABEL} readOnly value={String(status.themes)} testId="automatos-cloud-themes" />
      <SettingRow label={ITEMS_LABEL} readOnly value={itemsHeldLine(status.items)} testId="automatos-cloud-items" />
      <p className="m-0 py-4 text-xs text-muted-foreground" data-testid="automatos-cloud-turn-off">
        {isEnterprise ? TURN_OFF_ENTERPRISE : TURN_OFF}
      </p>
    </SettingsCard>
  )
}

function Fact({ label, value, testId }: { readonly label: string; readonly value: string; readonly testId: string }) {
  return (
    <div className="flex flex-col gap-0.5 text-[13px]">
      <dt className="text-muted-foreground">{label}</dt>
      <dd className="m-0 break-words text-foreground" data-testid={testId}>{value}</dd>
    </div>
  )
}

function SyncNow() {
  const sync = useCloudSync()
  const syncing = sync.isLoading
  const Icon = syncing ? Loader2 : RefreshCw
  return (
    <div className="flex">
      <Button type="button" variant="outline" className={OUTLINE_BUTTON} disabled={syncing} aria-busy={syncing} onClick={() => sync.mutate()}>
        <Icon className={syncing ? 'mr-1.5 h-3.5 w-3.5 animate-spin' : 'mr-1.5 h-3.5 w-3.5'} aria-hidden="true"
          data-testid={syncing ? 'automatos-cloud-spinner' : undefined} />
        {SYNC_NOW}
      </Button>
    </div>
  )
}

/** The last Sync, and Sync now (none for a person who may only read). */
export function LastSyncCard({ status, readOnly }: { readonly status: CloudSyncStatus; readonly readOnly: boolean }) {
  return (
    <SideCard title={LAST_SYNC_TITLE} testId="automatos-cloud-last">
      <dl className="m-0 flex flex-col gap-2">
        <Fact label={LAST_SUCCESS_LABEL} value={formatRelative(status.lastSuccessAt)} testId="automatos-cloud-success" />
        <Fact label={LAST_CHECK_LABEL} value={formatRelative(status.lastAttemptAt)} testId="automatos-cloud-attempt" />
        <Fact label={LAST_ERROR_LABEL} value={status.lastError ?? NO_ERROR} testId="automatos-cloud-error" />
        <Fact
          label={COUNTS_LABEL} value={status.lastSuccessAt ? countsLine(status.counts) : NOT_SYNCED_YET}
          testId="automatos-cloud-counts"
        />
      </dl>
      {!readOnly && <SyncNow />}
    </SideCard>
  )
}
