'use client'

/**
 * PRD-287 D7 — a model's details, inside the popup: facts only. What it accepts, what it can do,
 * its size, its price, who makes it, who serves it and who pays. No rating, no "recommended for",
 * no calculator. When it cannot be chosen the server's reason is shown, and it offers no choice. In the
 * several-at-once form it ticks or unticks the model under the list's own rule (`canTick`).
 */
import { ArrowLeft } from 'lucide-react'

import { Button } from '@/components/ui/button'
import {
  BACK_TO_LIST, CHOOSE_THIS_MODEL, FACT_ACCEPTS, FACT_CAN, FACT_MAKER, FACT_PRICE, FACT_SERVED_BY, FACT_SIZE,
  FACT_WHO_PAYS, NOT_CALLABLE_NOW, TICK_THIS_MODEL, UNTICK_THIS_MODEL, whoPaysLabel,
} from './model-copy'
import { abilityFacts, acceptsText, priceText, sizeText } from './model-facts'
import { isChoosable } from './model-types'
import type { CatalogModel } from './model-types'
import { canTick, isPicked } from './pick-mode'
import type { PickMode } from './pick-mode'
import { reasonWords } from './reason-words'
import type { KeyPermission } from './use-key-permission'

function Fact({ term, children }: { term: string; children: string }) {
  return (
    <div className="grid grid-cols-3 gap-2 py-1.5 text-sm">
      <dt className="text-muted-foreground">{term}</dt>
      <dd className="col-span-2">{children}</dd>
    </div>
  )
}

export interface ModelDetailsProps {
  model: CatalogModel
  mode: PickMode
  permission: KeyPermission
  onBack: () => void
}

export function ModelDetails({ model, mode, permission, onBack }: ModelDetailsProps) {
  const abilities = abilityFacts(model).map(([label, value]) => `${label}: ${value}`).join(', ')
  const choosable = isChoosable(model)
  return (
    <div className="space-y-4" data-testid="model-details">
      <Button type="button" variant="ghost" size="sm" className="rounded-full" onClick={onBack}>
        <ArrowLeft className="mr-1.5 h-4 w-4" aria-hidden="true" />
        {BACK_TO_LIST}
      </Button>
      <div className="space-y-1">
        <h3 className="text-lg font-semibold">{model.display_name}</h3>
        <p className="text-xs text-muted-foreground">{model.model_id}</p>
      </div>
      <dl className="divide-y divide-border/30">
        <Fact term={FACT_MAKER}>{model.vendor}</Fact>
        <Fact term={FACT_SERVED_BY}>{model.serving_provider_label}</Fact>
        <Fact term={FACT_WHO_PAYS}>{whoPaysLabel(model.who_pays) ?? NOT_CALLABLE_NOW}</Fact>
        <Fact term={FACT_ACCEPTS}>{acceptsText(model)}</Fact>
        <Fact term={FACT_CAN}>{abilities}</Fact>
        <Fact term={FACT_SIZE}>{sizeText(model)}</Fact>
        <Fact term={FACT_PRICE}>{priceText(model)}</Fact>
      </dl>
      {model.note && <p className="text-xs text-muted-foreground">{model.note.message}</p>}
      {model.not_choosable_reason && (
        <p className="text-sm text-warning">{reasonWords(model.not_choosable_reason, mode, permission)}</p>
      )}
      {mode.kind === 'one' && choosable && (
        <Button type="button" onClick={() => mode.onPick(model)}>{CHOOSE_THIS_MODEL}</Button>
      )}
      {mode.kind === 'many' && (
        <Button type="button" disabled={!canTick(mode, model)} onClick={() => mode.onToggle(model)}>
          {isPicked(mode, model) ? UNTICK_THIS_MODEL : TICK_THIS_MODEL}
        </Button>
      )}
    </div>
  )
}
