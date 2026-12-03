/**
 * A stand-in for the closed model field (components/models/model-field.tsx, tested in
 * components/models/__tests__), for the Settings screens that draw it: it shows what the screen
 * gave it and picks `stubPick.current` when its button is pressed. Use it from a test with
 *
 *   vi.mock('@/components/models/model-field', async () => ({ ModelField: (await import('./model-field-stub')).ModelFieldStub }))
 */
import React from 'react'

import type { ModelFieldProps } from '@/components/models/model-field'

export const PICK_BUTTON = 'Pick a model'

/** The pair the stand-in picks; a test sets `current` before pressing the button. */
export const stubPick = { current: { model_id: 'anthropic/claude-sonnet-5.5', provider: 'openrouter' } }

export function ModelFieldStub(props: ModelFieldProps) {
  return (
    <div
      data-testid="model-field"
      data-label={props.label}
      data-purpose={props.purpose}
      data-follows={String(Boolean(props.followsInstallDefault))}
    >
      <span data-testid="model-field-value">{`${props.value.model_id ?? ''}|${props.value.provider ?? ''}`}</span>
      <button type="button" onClick={() => props.onChange(stubPick.current.model_id, stubPick.current.provider)}>
        {PICK_BUTTON}
      </button>
    </div>
  )
}
