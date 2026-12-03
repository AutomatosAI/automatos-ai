'use client'

/**
 * PRD-287 §4.4 — the several-at-once form: the popup's list with tick boxes and an optional
 * maximum, returning a list of `{ model_id, provider }`. It serves the owner's limit list, the
 * allowed-model lists (D15) and the cost comparison (up to four). The chosen models are listed
 * above the list, each with a button to take it off, so one outside the loaded page stays in view.
 *
 * Adding to a list (the owner's limit), `hide` leaves out what is already on it and `tickableReason`
 * names a reason that does not bar ticking here (`pick-scope.ts`).
 */
import { useMemo } from 'react'
import { X } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { chosenCount, upTo } from './model-copy'
import { ModelBrowserView } from './model-browser'
import { isChoosable, isSameRoute, routeOf } from './model-types'
import type { CatalogModel, ModelPurpose, ModelRoute } from './model-types'
import { scopedGroups } from './pick-scope'
import { useKeyPermission } from './use-key-permission'
import { useModelBrowser } from './use-model-browser'

export interface ModelMultiPickerProps {
  purpose: ModelPurpose
  /** The routes chosen now. */
  value: readonly ModelRoute[]
  onChange: (routes: ModelRoute[]) => void
  /** At most this many (the cost comparison: four); none when omitted. */
  max?: number | null
  /** What the list is for: the group's accessible name. */
  label: string
  /** Routes not offered at all: those already on the list being added to. */
  hide?: readonly ModelRoute[]
  /** A reason code that does not bar ticking a model here (adding to the owner's list: `outside_limit`). */
  tickableReason?: string | null
}

const NOTHING_HIDDEN: readonly ModelRoute[] = []

/** The list after ticking or unticking `model`; a model that cannot be chosen, or one past the maximum, changes nothing. */
export function toggledRoutes(routes: readonly ModelRoute[], model: CatalogModel, max: number | null): ModelRoute[] {
  if (routes.some((route) => isSameRoute(route, model))) return routes.filter((route) => !isSameRoute(route, model))
  if (!isChoosable(model) || (max !== null && routes.length >= max)) return [...routes]
  return [...routes, routeOf(model)]
}

function ChosenRoutes({ routes, onRemove }: { routes: readonly ModelRoute[]; onRemove: (route: ModelRoute) => void }) {
  if (routes.length === 0) return null
  return (
    <ul className="flex flex-wrap gap-2" data-testid="chosen-models">
      {routes.map((route) => (
        <li key={`${route.provider}:${route.model_id}`}>
          <Badge variant="secondary" className="gap-1">
            {route.model_id}
            <button
              type="button"
              onClick={() => onRemove(route)}
              aria-label={`Take ${route.model_id} off`}
              className="rounded-full focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <X className="h-3 w-3" aria-hidden="true" />
            </button>
          </Badge>
        </li>
      ))}
    </ul>
  )
}

export function ModelMultiPicker(props: ModelMultiPickerProps) {
  const { purpose, value, onChange, max = null, label, hide = NOTHING_HIDDEN, tickableReason = null } = props
  const all = useModelBrowser(purpose, true)
  const scoped = hide.length > 0 || tickableReason !== null
  const groups = useMemo(
    () => (scoped ? scopedGroups(all.groups, { hide, tickableReason }) : all.groups),
    [scoped, all.groups, hide, tickableReason],
  )
  const browser = scoped ? { ...all, groups } : all
  const permission = useKeyPermission()
  const onToggle = (model: CatalogModel) => onChange(toggledRoutes(value, model, max))
  const onRemove = (removed: ModelRoute) => onChange(value.filter((route) => route !== removed))
  return (
    <div role="group" aria-label={label} className="space-y-3" data-testid="model-multi-picker">
      <p className="text-xs text-muted-foreground" aria-live="polite" data-testid="chosen-count">
        {chosenCount(value.length, max)}
        {max !== null && ` ${upTo(max)}`}
      </p>
      <ChosenRoutes routes={value} onRemove={onRemove} />
      <ModelBrowserView browser={browser} mode={{ kind: 'many', selected: value, max, onToggle }} permission={permission} />
    </div>
  )
}
