'use client'

/**
 * PRD-293 US-410 — what Settings → Icons reads and saves: the icon list and the icon style, each one install-wide
 * value read and written through `/api/system/config/{key}` (apiClient).
 *
 * The section reads them under keys of its own: the app's shared reads (`useSystemIcons`, `useIconStyle`) answer
 * an empty list or the default style when the read fails, which is right for drawing a menu and wrong for a
 * form, where a failed read must show as failed and never be saved over. After a save the section keeps the
 * value it sent and asks the app's shared reads to read again, so the menu and every icon follow.
 */
import { useCallback } from 'react'
import { useQuery, useQueryClient } from '@tanstack/react-query'

import { sectionReadOf } from '@/components/settings/parts/section-read'
import type { SectionRead } from '@/components/settings/parts/section-read'
import { systemConfigQueryKeys } from '@/hooks/use-system-config-api'
import { apiClient } from '@/lib/api-client'
import { FAILED_DETAIL } from './copy'
import { ICON_MAPPINGS_KEY, ICON_STYLE_KEY, mappingsOf, styleOf } from './icon-mappings'
import type { IconMappings } from './icon-mappings'

/** The section's own read of one stored value. */
export function iconsReadKey(key: string): readonly string[] {
  return ['settings', 'icons', key]
}

async function storedValue(key: string): Promise<unknown> {
  const answer = (await apiClient.getSystemConfigKey(key)) as { config_value?: unknown } | null
  return answer?.config_value
}

export interface IconsRead {
  readonly read: SectionRead
  /** Undefined until read. */
  readonly mappings: IconMappings | undefined
  readonly style: string | undefined
  /** Stores the whole list; rejects when the server refused it. */
  saveMappings(next: IconMappings): Promise<void>
  saveStyle(next: string): Promise<void>
}

export function useIconsRead(): IconsRead {
  const client = useQueryClient()
  const mappings = useQuery({
    queryKey: iconsReadKey(ICON_MAPPINGS_KEY),
    queryFn: async () => mappingsOf(await storedValue(ICON_MAPPINGS_KEY)),
    refetchOnWindowFocus: false,
  })
  const style = useQuery({
    queryKey: iconsReadKey(ICON_STYLE_KEY),
    queryFn: async () => styleOf(await storedValue(ICON_STYLE_KEY)),
    refetchOnWindowFocus: false,
  })
  const save = useCallback(async (key: string, value: IconMappings | string) => {
    await apiClient.updateSystemConfigKey(key, value)
    client.setQueryData(iconsReadKey(key), value)
    void client.invalidateQueries({ queryKey: systemConfigQueryKeys.configKey(key) })
    void client.invalidateQueries({ queryKey: systemConfigQueryKeys.config })
  }, [client])
  const saveMappings = useCallback((next: IconMappings) => save(ICON_MAPPINGS_KEY, next), [save])
  const saveStyle = useCallback((next: string) => save(ICON_STYLE_KEY, next), [save])
  return {
    read: sectionReadOf([mappings, style], FAILED_DETAIL),
    mappings: mappings.data,
    style: style.data,
    saveMappings,
    saveStyle,
  }
}
