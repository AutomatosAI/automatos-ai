'use client'

/**
 * PRD-287 §4.5, section 3 — the default model: the model Auto runs on (D23), drawn with the closed field
 * (`components/models`), with "Reset to this install's default". An owner or admin changes it; anyone
 * else reads it. See `use-default-model.ts` for where it is read and saved.
 */
import { Loader2, RotateCcw } from 'lucide-react'

import { ModelField } from '@/components/models/model-field'
import { ErrorState } from '@/components/shared/error-state'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import {
  DEFAULT_DESCRIPTION, DEFAULT_FAILED, DEFAULT_LABEL, DEFAULT_TITLE, LOADING_DEFAULT, MANAGERS_ONLY, RESET_TO_INSTALL,
} from './models-copy'
import { useDefaultModel } from './use-default-model'

export interface DefaultModelCardProps {
  /** An owner or admin of the workspace (the save needs `workspace:manage`). */
  canChange: boolean
}

function DefaultModelBody({ canChange }: DefaultModelCardProps) {
  const model = useDefaultModel()
  if (model.loading) return <p className="text-sm text-muted-foreground">{LOADING_DEFAULT}</p>
  if (model.failed) return <ErrorState description={DEFAULT_FAILED} onRetry={model.retry} className="py-4" />
  const { save, installDefault } = model
  return (
    <div className="space-y-3">
      <ModelField
        label={DEFAULT_LABEL}
        purpose="auto"
        value={{ model_id: model.route?.model_id ?? null, provider: model.route?.provider ?? null }}
        onChange={(modelId, provider) => save.mutate({ route: { model_id: modelId, provider }, reset: false })}
        followsInstallDefault={model.follows}
        disabled={!canChange || save.isLoading}
      />
      {canChange ? (
        <Button
          type="button"
          variant="outline"
          size="sm"
          className="rounded-full"
          disabled={!installDefault || model.follows || save.isLoading}
          onClick={() => installDefault && save.mutate({ route: installDefault, reset: true })}
        >
          {save.isLoading ? <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" aria-hidden="true" /> : <RotateCcw className="mr-1.5 h-3.5 w-3.5" aria-hidden="true" />}
          {RESET_TO_INSTALL}
        </Button>
      ) : (
        <p className="text-xs text-muted-foreground" data-testid="default-model-managers-only">{MANAGERS_ONLY}</p>
      )}
    </div>
  )
}

export function DefaultModelCard({ canChange }: DefaultModelCardProps) {
  return (
    <Card className="glass-card border-border/40" data-testid="default-model">
      <CardHeader className="pb-3">
        <CardTitle className="text-base">{DEFAULT_TITLE}</CardTitle>
        <CardDescription className="text-xs">{DEFAULT_DESCRIPTION}</CardDescription>
      </CardHeader>
      <CardContent className="pt-0">
        <DefaultModelBody canChange={canChange} />
      </CardContent>
    </Card>
  )
}
