'use client'

import { Lock } from 'lucide-react'
import { modelPolicyNoticeText, type ModelPolicy } from '@/lib/api/model-policy'

interface ModelPolicyNoticeProps {
  locked: boolean
  /** The active policy: under a lock on the install's own model server the notice names it (PRD-285 US-303). */
  policy?: ModelPolicy
  className?: string
}

/** Read-only banner shown in Settings & model pickers when the install model policy is locked. */
export function ModelPolicyNotice({ locked, policy, className = '' }: ModelPolicyNoticeProps) {
  if (!locked) return null
  return (
    <div
      role="status"
      data-testid="model-policy-locked-notice"
      className={`flex items-start gap-2 rounded-lg border border-border/60 bg-secondary/40 px-3 py-2.5 text-xs text-muted-foreground ${className}`}
    >
      <Lock className="mt-0.5 h-3.5 w-3.5 shrink-0 text-primary" aria-hidden="true" />
      <span>{modelPolicyNoticeText(policy)}</span>
    </div>
  )
}
