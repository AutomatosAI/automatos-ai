'use client'

/**
 * PRD-293 §4.5, US-208 — which of the person's sections hold something relied on that cannot work, each with the
 * server's short word ("No key", "Not connected") and its sentence (`GET /api/settings/attention`, read through
 * lib/settings/overview.ts). The server leaves out every section the person may not see; the list draws a mark
 * only on a row it draws, so only on a section the person has.
 *
 * One read per workspace, shared by every list on the page (the wide column, the switcher's panel, the phone's
 * list). A read that failed is no marks: the list is drawn as it is, and nothing else changes.
 */
import { useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'

import { useWorkspace } from '@/components/workspace-provider'
import { getSettingsAttention } from '@/lib/settings/overview'
import type { SettingsAttention } from '@/lib/settings/overview'

/** How long an answer is used before the page asks again: a fix made elsewhere shows within this. */
export const ATTENTION_STALE_MS = 30_000

export const settingsAttentionKey = (workspaceId: string | null) => ['settings', 'attention', workspaceId] as const

export type SettingsAttentionMarks = ReadonlyMap<string, SettingsAttention>

const NO_MARKS: SettingsAttentionMarks = new Map()

/** One mark per section, the first the answer gives. */
export function attentionBySection(entries: readonly SettingsAttention[]): SettingsAttentionMarks {
  const firsts = entries.filter((entry, index) => entries.findIndex((other) => other.section === entry.section) === index)
  return new Map(firsts.map((entry) => [entry.section, entry]))
}

export function useSettingsAttention(): SettingsAttentionMarks {
  const workspaceId = useWorkspace().workspace?.id ?? null
  const read = useQuery<readonly SettingsAttention[]>({
    queryKey: settingsAttentionKey(workspaceId),
    queryFn: getSettingsAttention,
    enabled: workspaceId !== null,
    staleTime: ATTENTION_STALE_MS,
    retry: false,
  })
  return useMemo(() => (read.data ? attentionBySection(read.data) : NO_MARKS), [read.data])
}
