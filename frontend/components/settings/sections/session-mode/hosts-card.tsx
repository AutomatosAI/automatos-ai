'use client'

/**
 * PRD-234 S4, PRD-253 S3.1 — the paired computers: each one's name, its state in words (connected, not running, or
 * its pairing state), the first eight characters of its id, and every command-line tool it announced (served, or why
 * not; for GitHub Copilot, whose seat it spends). A paired computer that is not running gets the command that
 * starts it. Closed, the card says how many are paired and how many of them are online (PRD-315 1.15).
 */
import { StateChip } from '@/components/settings/parts/chips'
import type { ChipTone } from '@/components/settings/parts/chips'
import { SettingRow } from '@/components/settings/parts/setting-row'
import { SettingsCard } from '@/components/settings/parts/settings-card'
import type { CardOpening } from '@/components/settings/parts/use-card-state'
import { HOSTS_LINE, HOSTS_TITLE, NOT_RUNNING_HINT, NO_HOSTS } from './copy'
import { hostCliLines } from './host-clis'
import type { HostCliInfo } from './host-clis'
import { hostStateWord, hostsSummary } from './session-mode-state'
import type { HostRow } from './session-mode-state'

const SHORT_ID_LENGTH = 8

function toneOf(host: HostRow): ChipTone {
  if (host.status !== 'paired') return 'resting'
  return host.online ? 'info' : 'warning'
}

/** Every CLI the host announced: served, or why not. */
function HostClis({ clis, hostId }: { readonly clis: Record<string, HostCliInfo> | null | undefined; readonly hostId: string }) {
  const lines = hostCliLines(clis)
  if (lines.length === 0) return null
  return (
    <ul className="m-0 flex list-none flex-col gap-0.5 p-0 text-xs text-muted-foreground" data-testid={`host-clis-${hostId}`}>
      {lines.map((line) => (
        <li key={line.id} className={line.served ? 'text-foreground' : undefined}>{line.text}</li>
      ))}
    </ul>
  )
}

function HostItem({ host }: { readonly host: HostRow }) {
  const state = <StateChip tone={toneOf(host)}>{hostStateWord(host)}</StateChip>
  return (
    <SettingRow
      label={host.name} keyName={host.id.slice(0, SHORT_ID_LENGTH)} testId={`host-${host.id}`}
      readOnly value={state}
    >
      <HostClis clis={host.capabilities?.clis} hostId={host.id} />
    </SettingRow>
  )
}

export interface HostsListProps {
  readonly hosts: readonly HostRow[]
  readonly opening: CardOpening
}

export function HostsList({ hosts, opening }: HostsListProps) {
  return (
    <SettingsCard title={HOSTS_TITLE} description={HOSTS_LINE} summary={hostsSummary(hosts)} testId="session-hosts" {...opening}>
      {hosts.length === 0 && <p className="m-0 py-4 text-[13px] text-muted-foreground">{NO_HOSTS}</p>}
      {hosts.map((host) => <HostItem key={host.id} host={host} />)}
      {hosts.some((host) => host.status === 'paired' && !host.online) && (
        <p className="m-0 py-3 text-xs text-muted-foreground">{NOT_RUNNING_HINT}</p>
      )}
    </SettingsCard>
  )
}
