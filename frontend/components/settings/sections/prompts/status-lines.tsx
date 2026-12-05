'use client'

/**
 * PRD-294 §4.8 — the plain lines of Settings → Prompts: something asked for that is not there ("not found"),
 * a read inside an opened prompt that failed (with Retry: never drawn as an empty list), and a quiet line.
 */
import { Button } from '@/components/ui/button'
import { OUTLINE_BUTTON } from '@/components/settings/parts/chips'
import { RETRY } from '@/components/shared/page/page-copy'

export function NotFoundLine({ text, testId }: { readonly text: string; readonly testId: string }) {
  return <p role="status" className="m-0 text-[13px] text-muted-foreground" data-testid={testId}>{text}</p>
}

export function QuietLine({ text, testId }: { readonly text: string; readonly testId?: string }) {
  return <p className="m-0 text-[13px] leading-normal text-muted-foreground" data-testid={testId}>{text}</p>
}

export interface FailedLineProps {
  readonly text: string
  readonly onRetry: () => void
  readonly testId: string
}

export function FailedLine({ text, onRetry, testId }: FailedLineProps) {
  return (
    <div role="alert" className="flex flex-col items-start gap-2" data-testid={testId}>
      <p className="m-0 text-[13px] leading-normal text-foreground">{text}</p>
      <Button type="button" variant="outline" className={OUTLINE_BUTTON} onClick={onRetry}>{RETRY}</Button>
    </div>
  )
}
