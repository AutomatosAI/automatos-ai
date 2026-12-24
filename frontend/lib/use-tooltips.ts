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

/**
 * Utility function to check if tooltip exists
 * 
 * @param id - Tooltip ID
 * @returns True if tooltip exists
 */
export function hasTooltip(id: string): boolean {
  const parts = id.split('.')
  let current: any = tooltipsData

  for (const part of parts) {
    if (current && typeof current === 'object' && part in current) {
      current = current[part]
    } else {
      return false
    }
  }

  return current && typeof current === 'object' && 'text' in current
}

/**
 * Get all available tooltip IDs (for debugging/documentation)
 * 
 * @returns Array of all tooltip paths
 */
export function getAllTooltipIds(): string[] {
  const ids: string[] = []

  function traverse(obj: any, path: string = '') {
    for (const key in obj) {
      const newPath = path ? `${path}.${key}` : key
      const value = obj[key]

      if (value && typeof value === 'object') {
        if ('text' in value) {
          // This is a tooltip
          ids.push(newPath)
        } else {
          // This is a category, traverse deeper
          traverse(value, newPath)
        }
      }
    }
  }

  traverse(tooltipsData)
  return ids
}

/**
 * Get tooltip count (for documentation/stats)
 * 
 * @returns Total number of tooltips
 */
export function getTooltipCount(): number {
  return getAllTooltipIds().length
}

