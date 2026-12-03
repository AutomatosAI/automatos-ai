'use client'

/**
 * PRD-291 §4.3, §4.6 — a category's icon, as General's Category picker and the New agent form's both draw it: the
 * host's icon for the category (`system_icon_mappings`) where it has one, else `AGENT_CATEGORIES`' own icon, in a
 * token colour (the old screens used fixed palette classes).
 */
import type { LucideIcon } from 'lucide-react'

import { PremiumIcon } from '@/components/shared'
import { useSystemIcons } from '@/hooks/use-system-config-api'

const ICON_SIZE = 16
const ICON_CLASS = 'text-muted-foreground'

/** The host's icon name for each category id. */
export type CategoryIcons = Readonly<Record<string, string | undefined>>

export function useCategoryIcons(): CategoryIcons {
  const { data } = useSystemIcons()
  return (data ?? {}) as CategoryIcons
}

export interface CategoryIconProps {
  readonly fallback: LucideIcon
  /** The host's icon name for the category, when it has one. */
  readonly premium: string | undefined
}

export function CategoryIcon({ fallback: Fallback, premium }: CategoryIconProps) {
  if (premium) return <PremiumIcon name={premium} size={ICON_SIZE} className={ICON_CLASS} />
  return <Fallback className={`h-4 w-4 ${ICON_CLASS}`} aria-hidden="true" />
}
