'use client'

/**
 * PRD-287 §4.4 — the closed field: what a page shows in place of a model dropdown. It shows the
 * model's name, the provider serving it when that is not its maker, and who pays, with the line
 * under it for its state: cannot run (the server's sentence), running through another provider,
 * following the install's default, set by the install. Pressing it opens the model popup; a pick
 * calls `onChange(modelId, servingProvider)`, the pair every model save stores.
 *
 * It is a button with a label (`label` names what the model is for); the state line is its
 * description. Set by the install, it is not changeable and says so.
 */
import { useId, useState } from 'react'
import { AlertTriangle, ChevronDown, Lock } from 'lucide-react'

import { cn } from '@/lib/utils'
import { fieldLabel, fieldView } from './field-view'
import type { FieldView } from './field-view'
import { CHOOSE_A_MODEL, FOLLOWS_INSTALL_DEFAULT, SET_BY_INSTALL, servedBy } from './model-copy'
import { ModelPopup } from './model-popup'
import type { CatalogModel, ModelPurpose, ModelValue } from './model-types'
import { useCurrentModel } from './use-current-model'

export interface ModelFieldProps {
  /** What the model is for, e.g. "Model": the button's label. */
  label: string
  /** The page's stored pair; either part may be empty. */
  value: ModelValue
  purpose: ModelPurpose
  /** The pick: the model id and the provider that serves it (what the save stores as `provider`). */
  onChange: (modelId: string, servingProvider: string) => void
  /** Auto follows the install's default model (it has no model of its own). */
  followsInstallDefault?: boolean
  /** The label of the provider serving the model by fallback (R6), when the page knows it. */
  runningThroughLabel?: string | null
  /** The install chose this model: not changeable here. */
  setByInstall?: boolean
  disabled?: boolean
  className?: string
}

const TONE_CLASS = { muted: 'text-muted-foreground', problem: 'text-warning' } as const

function FieldLines({ view, followsInstallDefault, setByInstall }: { view: FieldView; followsInstallDefault: boolean; setByInstall: boolean }) {
  const { status } = view
  return (
    <>
      {status && (
        <span className={cn('flex items-start gap-1', TONE_CLASS[status.tone])} data-testid="model-field-status" data-tone={status.tone}>
          {status.tone === 'problem' && <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" aria-hidden="true" />}
          {status.text}
        </span>
      )}
      {followsInstallDefault && <span className="text-muted-foreground" data-testid="model-field-default">{FOLLOWS_INSTALL_DEFAULT}</span>}
      {setByInstall && (
        <span className="flex items-center gap-1 text-muted-foreground" data-testid="model-field-install">
          <Lock className="h-3 w-3" aria-hidden="true" />
          {SET_BY_INSTALL}
        </span>
      )}
    </>
  )
}

function FieldFace({ view }: { view: FieldView }) {
  return (
    <span className="flex min-w-0 flex-1 flex-col items-start gap-0.5 text-left">
      <span className={cn('truncate', view.name ? 'text-foreground' : 'text-muted-foreground')}>{view.name ?? CHOOSE_A_MODEL}</span>
      {(view.servedBy || view.whoPays) && (
        <span className="text-xs text-muted-foreground">
          {view.servedBy && <span data-testid="model-field-served-by">{servedBy(view.servedBy)}</span>}
          {view.servedBy && view.whoPays && ' · '}
          {view.whoPays && <span data-testid="model-field-who-pays">{view.whoPays}</span>}
        </span>
      )}
    </span>
  )
}

export function ModelField(props: ModelFieldProps) {
  const { label, value, purpose, onChange, followsInstallDefault = false, setByInstall = false, disabled = false } = props
  const [open, setOpen] = useState(false)
  const describedBy = useId()
  const lookup = useCurrentModel(value, purpose)
  const view = fieldView({ value, lookup, runningThroughLabel: props.runningThroughLabel })
  const locked = setByInstall || disabled
  const pick = (model: CatalogModel) => onChange(model.model_id, model.serving_provider)
  return (
    <div className={cn('space-y-1', props.className)} data-testid="model-field">
      <button
        type="button"
        aria-label={fieldLabel(label, view)}
        aria-describedby={describedBy}
        aria-haspopup="dialog"
        disabled={locked}
        onClick={() => setOpen(true)}
        className="flex min-h-[2.5rem] w-full items-center gap-2 rounded-full border border-border/50 bg-background/50 px-4 py-2 text-sm backdrop-blur transition-colors hover:border-primary/40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-70"
      >
        <FieldFace view={view} />
        {!locked && <ChevronDown className="h-4 w-4 shrink-0 text-muted-foreground" aria-hidden="true" />}
      </button>
      <div id={describedBy} className="space-y-0.5 px-4 text-xs">
        <FieldLines view={view} followsInstallDefault={followsInstallDefault} setByInstall={setByInstall} />
      </div>
      {!locked && (
        <ModelPopup open={open} onOpenChange={setOpen} purpose={purpose} current={value} problem={view.problem} onPick={pick} />
      )}
    </div>
  )
}
