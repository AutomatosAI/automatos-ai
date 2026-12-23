'use client'

/**
 * The AI tools as the Brand kit page edits them: the default per media type and the two caps, over what the server
 * last answered. They are the workspace's own setting, not the kit's, so they have their own Save.
 */
import { useState } from 'react'

import { useUpdateSocialMediaTools } from '@/hooks/use-media-tools'
import type { SocialMediaToolsResponse, SocialMediaType } from '@/lib/brand-style-types'

interface AiToolsEdits {
  readonly defaults: Record<SocialMediaType, string>
  readonly monthly: string
  readonly perPost: string
}

function editsOf(tools: SocialMediaToolsResponse): AiToolsEdits {
  return { defaults: tools.defaults, monthly: String(tools.caps.monthly_usd), perPost: String(tools.caps.per_post_usd) }
}

function isAmount(value: string): boolean {
  return value.trim() !== '' && Number.isFinite(Number(value)) && Number(value) >= 0
}

/** An amount is compared as a number: "30.00" over a stored 30 is no change. */
function capChanged(value: string, stored: number): boolean {
  return !isAmount(value) || Number(value) !== stored
}

export function useAiToolsDraft(tools: SocialMediaToolsResponse | undefined) {
  const update = useUpdateSocialMediaTools()
  // What was typed, over the answer it was typed on: a new answer from the server shows as it is.
  const [typed, setTyped] = useState<{ readonly over: SocialMediaToolsResponse; readonly edits: AiToolsEdits } | null>(null)
  if (!tools) return null
  const edits = typed?.over === tools ? typed.edits : editsOf(tools)
  const change = (changes: Partial<AiToolsEdits>) => setTyped({ over: tools, edits: { ...edits, ...changes } })

  // Only the defaults changed here: one stored before a toolkit was disconnected is left as it is.
  const types = Object.keys(edits.defaults) as SocialMediaType[]
  const changed = Object.fromEntries(types.filter((type) => edits.defaults[type] !== tools.defaults[type]).map((type) => [type, edits.defaults[type]]))
  const defaultsChanged = Object.keys(changed).length > 0
  return {
    ...edits,
    setDefault: (type: SocialMediaType, value: string) => change({ defaults: { ...edits.defaults, [type]: value } }),
    setMonthly: (monthly: string) => change({ monthly }),
    setPerPost: (perPost: string) => change({ perPost }),
    unsaved: defaultsChanged || capChanged(edits.monthly, tools.caps.monthly_usd) || capChanged(edits.perPost, tools.caps.per_post_usd),
    capsValid: isAmount(edits.monthly) && isAmount(edits.perPost),
    saving: update.isLoading,
    save: () => update.mutate({
      ...(defaultsChanged ? { defaults: changed } : {}), monthly_cap_usd: Number(edits.monthly), per_post_cap_usd: Number(edits.perPost),
    }),
  }
}

export type AiToolsDraft = NonNullable<ReturnType<typeof useAiToolsDraft>>
