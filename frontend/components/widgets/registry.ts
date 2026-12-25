/**
 * Widget Registry for PRD-38.1 Widget Architecture
 *
 * Central registry for all widget types. This allows dynamic widget
 * registration and lookup, enabling extensibility for future phases.
 */

import type { WidgetType, WidgetDefinition } from './types'

/**
 * Internal registry map
 */
const widgetRegistry = new Map<WidgetType, WidgetDefinition>()

/**
 * Register a widget definition
 * @param definition - The widget definition to register
 */
export function registerWidget<TData = unknown>(
  definition: WidgetDefinition<TData>
): void {
  if (widgetRegistry.has(definition.type)) {
    console.warn(
      `[Widget Registry] Widget type "${definition.type}" is already registered. Overwriting.`
    )
  }
  widgetRegistry.set(definition.type, definition as WidgetDefinition)
}

/**
 * Get a widget definition by type
 * @param type - The widget type to look up
 * @returns The widget definition or undefined if not found
 */
export function getWidget(type: WidgetType): WidgetDefinition | undefined {
  return widgetRegistry.get(type)
}

/**
 * Get all registered widget types
 * @returns Array of all registered widget type strings
 */
export function getRegisteredTypes(): WidgetType[] {
  return Array.from(widgetRegistry.keys())
}

/**
 * Check if a widget type is registered
 * @param type - The widget type to check
 * @returns True if the widget type is registered
 */
export function isWidgetRegistered(type: WidgetType): boolean {
  return widgetRegistry.has(type)
}
