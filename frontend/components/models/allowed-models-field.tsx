'use client'

/**
 * PRD-287 D15 (US-408) — an allowed-model list on a screen: a lean agent's (`configuration.model_allow_list`)
 * and a server key's (`model_allow_list`). It shows the list, and "Choose models" opens the several-at-once
 * form (`ModelMultiPicker`) in place to change it; the screen around it saves the list through its own
 * route, as it saves its other fields.
 *
 * The form mounts only once "Choose models" is pressed, so the screen reads no catalogue until the person
 * asks; its module loads then too (`lazy`), so a screen that only shows the list (the agent's Model tab,
 * the create-key form) does not carry the popup's code and reads. Each entry is the pair the route
 * stores, `{ provider, model_id }`.
 */
import { Suspense, lazy, useId, useState } from 'react'

import { Button } from '@/components/ui/button'
import { CHOOSE_MODELS, DONE_CHOOSING, LOADING_MODELS, routeText } from './model-copy'
import type { ModelRoute } from './model-types'

/** The most models an allowed-models list takes: the backend's bound (`ALLOW_LIST_MAX_ENTRIES`). */
export const ALLOWED_MODELS_MAX = 200

const ModelMultiPicker = lazy(() => import('./model-multi-picker').then((module) => ({ default: module.ModelMultiPicker })))

export interface AllowedModelsFieldProps {
  /** What the list is for: the field's heading and the form's accessible name. */
  label: string
  /** One or two sentences on what the list does. */
  description: string
  /** What an empty list means, in words. */
  emptyText: string
  value: readonly ModelRoute[]
  onChange: (routes: ModelRoute[]) => void
  /** The list is read only here. */
  disabled?: boolean
}

function ChosenList({ routes, emptyText }: { routes: readonly ModelRoute[]; emptyText: string }) {
  if (routes.length === 0) return <p className="text-xs text-muted-foreground" data-testid="allowed-models-empty">{emptyText}</p>
  return (
    <ul className="space-y-1 text-xs" data-testid="allowed-models-list">
      {routes.map((route) => (
        <li key={`${route.provider}:${route.model_id}`} className="rounded-xl border border-border/30 bg-secondary/20 px-3 py-1.5">
          {routeText(route.model_id, route.provider)}
        </li>
      ))}
    </ul>
  )
}

export function AllowedModelsField({ label, description, emptyText, value, onChange, disabled = false }: AllowedModelsFieldProps) {
  const [open, setOpen] = useState(false)
  const headingId = useId()
  const formId = useId()
  return (
    <div className="space-y-2" role="group" aria-labelledby={headingId} data-testid="allowed-models">
      <p id={headingId} className="text-sm font-medium">{label}</p>
      <p className="text-xs text-muted-foreground">{description}</p>
      {!open && <ChosenList routes={value} emptyText={emptyText} />}
      {!disabled && (
        <Button type="button" variant="outline" size="sm" className="rounded-full" aria-expanded={open} aria-controls={formId}
          onClick={() => setOpen(!open)}>
          {open ? DONE_CHOOSING : CHOOSE_MODELS}
        </Button>
      )}
      <div id={formId}>
        {open && !disabled && (
          <Suspense fallback={<p className="text-xs text-muted-foreground">{LOADING_MODELS}</p>}>
            <ModelMultiPicker label={label} purpose="agent" value={value} onChange={onChange} max={ALLOWED_MODELS_MAX} />
          </Suspense>
        )}
      </div>
    </div>
  )
}
