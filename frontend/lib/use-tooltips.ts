'use client'

import { useMemo } from 'react'
import tooltipsData from './tooltips.json'

/**
 * Tooltip data structure
 */
export interface TooltipData {
  text: string
  docLink?: string
  example?: string
}

/**
 * Hook for accessing tooltip data
 * 
 * @param id - Dot-notation path to tooltip (e.g., "agents.roster.create_button")
 * @returns Tooltip data object or null if not found
 * 
 * @example
 * ```tsx
 * const tooltip = useTooltip('agents.roster.create_button')
 * 
 * if (tooltip) {
 *   <HelpTooltip 
 *     text={tooltip.text}
 *     docLink={tooltip.docLink}
 *   />
 * }
 * ```
 */
export function useTooltip(id: string): TooltipData | null {
  return useMemo(() => {
    const parts = id.split('.')
    let current: any = tooltipsData

    // Traverse nested object using dot notation
    for (const part of parts) {
      if (current && typeof current === 'object' && part in current) {
        current = current[part]
      } else {
        console.warn(`Tooltip not found: ${id}`)
        return null
      }
    }

    // Return if it's a tooltip object (has "text" property)
    if (current && typeof current === 'object' && 'text' in current) {
      return current as TooltipData
    }

    console.warn(`Tooltip data invalid for: ${id}`)
    return null
  }, [id])
}
