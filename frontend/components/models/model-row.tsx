'use client'

/**
 * PRD-287 §4.4 — one model in the list: its name, the suggested mark, its short facts and who pays,
 * a note that does not bar it (no tool calling), and the reason when it cannot be chosen. In the
 * popup the row is a button that picks it; in the several-at-once form it is a tick box. A model
 * that cannot be chosen keeps its reason in view and cannot be picked. Nothing is said by colour
 * alone: each mark has its words and an icon.
 */
import { useId } from 'react'
import { AlertTriangle, Check, Info, Star } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { cn } from '@/lib/utils'
import { CURRENT, DETAILS, SUGGESTED, whoPaysLabel } from './model-copy'
import { shortFacts } from './model-facts'
import { isChoosable } from './model-types'
import type { CatalogModel } from './model-types'
import { canTick, isPicked } from './pick-mode'
import type { PickMode } from './pick-mode'
import { reasonWords } from './reason-words'
import type { KeyPermission } from './use-key-permission'

const ROW_CLASS = 'flex items-start gap-3 rounded-2xl border border-border/30 bg-secondary/20 p-3 transition-colors'

interface RowMetaProps {
  id: string
  model: CatalogModel
  picked: boolean
  /** Why it cannot be chosen, in words; null when it can. */
  reason: string | null
}

function RowMeta({ id, model, picked, reason }: RowMetaProps) {
  const pays = whoPaysLabel(model.who_pays)
  const facts = [shortFacts(model), pays].filter(Boolean).join(' · ')
  return (
    <span id={id} className="flex flex-col gap-1 text-left">
      <span className="flex flex-wrap items-center gap-2">
        {model.is_suggested && (
          <Badge variant="outline" className="gap-1 text-xs" data-testid="suggested-mark">
            <Star className="h-3 w-3 text-primary" aria-hidden="true" />
            {SUGGESTED}
          </Badge>
        )}
        {picked && (
          <Badge variant="secondary" className="gap-1 text-xs">
            <Check className="h-3 w-3" aria-hidden="true" />
            {CURRENT}
          </Badge>
        )}
        {facts && <span className="text-xs text-muted-foreground">{facts}</span>}
      </span>
      {model.note && (
        <span className="flex items-start gap-1 text-xs text-muted-foreground" data-testid="model-note">
          <Info className="mt-0.5 h-3 w-3 shrink-0" aria-hidden="true" />
          {model.note.message}
        </span>
      )}
      {reason && (
        <span className="flex items-start gap-1 text-xs text-warning" data-testid="model-reason">
          <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" aria-hidden="true" />
          {reason}
        </span>
      )}
    </span>
  )
}

interface ModelRowProps {
  model: CatalogModel
  mode: PickMode
  permission: KeyPermission
  onDetails: (model: CatalogModel) => void
}

/** The several-at-once form's tick box: a model that cannot be chosen, or past the maximum, is not tickable. */
function TickBox({ model, mode, metaId }: { model: CatalogModel; mode: Extract<PickMode, { kind: 'many' }>; metaId: string }) {
  return (
    <Checkbox
      data-model-row=""
      checked={isPicked(mode, model)}
      disabled={!canTick(mode, model)}
      onCheckedChange={() => mode.onToggle(model)}
      aria-label={model.display_name}
      aria-describedby={metaId}
      className="mt-1"
    />
  )
}

/** The popup's row button. A model that cannot be chosen stays focusable, so its reason is read, but picks nothing. */
function PickButton({ model, mode, metaId }: { model: CatalogModel; mode: Extract<PickMode, { kind: 'one' }>; metaId: string }) {
  const choosable = isChoosable(model)
  return (
    <button
      data-model-row=""
      type="button"
      aria-label={model.display_name}
      aria-describedby={metaId}
      aria-disabled={!choosable}
      aria-current={isPicked(mode, model) ? 'true' : undefined}
      onClick={() => choosable && mode.onPick(model)}
      className={cn(
        'block w-full rounded-xl text-left text-sm font-medium focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring',
        choosable ? 'cursor-pointer hover:text-primary' : 'cursor-not-allowed text-muted-foreground',
      )}
    >
      {model.display_name}
    </button>
  )
}

export function ModelRow({ model, mode, permission, onDetails }: ModelRowProps) {
  const metaId = `${useId()}-meta`
  const picked = isPicked(mode, model)
  const reason = model.not_choosable_reason ? reasonWords(model.not_choosable_reason, mode, permission) : null
  return (
    <li
      className={cn(ROW_CLASS, picked ? 'border-primary/40' : 'hover:border-primary/40')}
      data-testid="model-row"
      data-model={model.model_id}
      data-choosable={isChoosable(model) ? 'true' : 'false'}
    >
      {mode.kind === 'many' && <TickBox model={model} mode={mode} metaId={metaId} />}
      <div className="min-w-0 flex-1 space-y-1">
        {mode.kind === 'one'
          ? <PickButton model={model} mode={mode} metaId={metaId} />
          : <span className="block text-sm font-medium">{model.display_name}</span>}
        <RowMeta id={metaId} model={model} picked={picked} reason={reason} />
      </div>
      <Button
        type="button"
        variant="ghost"
        size="sm"
        className="shrink-0 rounded-full text-xs"
        onClick={() => onDetails(model)}
        aria-label={`${DETAILS}: ${model.display_name}`}
      >
        {DETAILS}
      </Button>
    </li>
  )
}
