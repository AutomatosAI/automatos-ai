'use client'

/**
 * PRD-222 US-013, kept by PRD-287 D12 — where the key card is not told the provider (onboarding's power-up and the
 * trial-ended banner), the person picks it: OpenRouter is the one recommendation, with how to get its key, and every
 * other provider the registry offers a key for sits collapsed beneath it (PRD-236).
 */
import { useMemo, useState } from 'react'
import { ChevronDown, ExternalLink, KeyRound } from 'lucide-react'

import { providersForByok, useProviderRegistry } from '@/hooks/use-provider-registry'
import { cn } from '@/lib/utils'
import {
  HOW_TO_GET_OPENROUTER_KEY, OPENROUTER_KEYS_URL, OTHER_PROVIDERS, RECOMMENDED_LABEL, RECOMMENDED_OPENROUTER,
  RECOMMENDED_PROVIDER,
} from './key-card-copy'

export function OpenRouterRecommendation({ testIdPrefix }: { testIdPrefix: string }) {
  return (
    <div className="space-y-2 rounded-lg border border-primary/20 bg-primary/5 p-3">
      <div className="flex items-center gap-2">
        <KeyRound className="h-3.5 w-3.5 text-primary" aria-hidden="true" />
        <span className="text-xs font-medium text-foreground">{RECOMMENDED_OPENROUTER}</span>
      </div>
      <a
        href={OPENROUTER_KEYS_URL}
        target="_blank"
        rel="noopener noreferrer"
        data-testid={`${testIdPrefix}-howto`}
        className="inline-flex items-center gap-1 text-xs text-primary hover:underline"
      >
        {HOW_TO_GET_OPENROUTER_KEY}
        <ExternalLink className="h-3 w-3" aria-hidden="true" />
      </a>
    </div>
  )
}

export interface OtherProvidersProps {
  provider: string
  onPick: (provider: string) => void
  testIdPrefix: string
}

/** The other providers, collapsed; the chosen one is marked by `aria-pressed` as well as its colour. */
export function OtherProviders({ provider, onPick, testIdPrefix }: OtherProvidersProps) {
  const registry = useProviderRegistry()
  const [open, setOpen] = useState(false)
  const chips = useMemo(
    () => [
      { value: RECOMMENDED_PROVIDER, label: RECOMMENDED_LABEL },
      ...providersForByok(registry)
        .filter((spec) => spec.slug !== RECOMMENDED_PROVIDER)
        .map((spec) => ({ value: spec.slug, label: spec.label })),
    ],
    [registry],
  )
  return (
    <div>
      <button
        type="button"
        onClick={() => setOpen((shown) => !shown)}
        aria-expanded={open}
        data-testid={`${testIdPrefix}-others-toggle`}
        className="inline-flex items-center gap-1 text-xs text-muted-foreground transition-colors hover:text-foreground"
      >
        <ChevronDown className={cn('h-3 w-3 transition-transform', open && 'rotate-180')} aria-hidden="true" />
        {OTHER_PROVIDERS}
      </button>
      {open && (
        <div className="mt-2 flex flex-wrap gap-1.5" data-testid={`${testIdPrefix}-others`}>
          {chips.map((chip) => (
            <button
              key={chip.value}
              type="button"
              aria-pressed={provider === chip.value}
              onClick={() => onPick(chip.value)}
              className={cn(
                'rounded-full border px-2.5 py-1 text-xs transition-colors',
                provider === chip.value
                  ? 'border-primary/40 bg-primary/10 text-primary'
                  : 'border-border text-muted-foreground hover:text-foreground',
              )}
            >
              {chip.label}
            </button>
          ))}
        </div>
      )}
    </div>
  )
}
