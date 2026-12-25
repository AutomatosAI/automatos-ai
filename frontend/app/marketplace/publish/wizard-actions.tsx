import { ChevronRight, Loader2, Save, Send } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { cn } from '@/lib/utils'

interface WizardActionsProps {
  /** The last step is on screen. */
  readonly last: boolean
  /** The widget is published: a save changes it for everyone, so it is offered once, at the end. */
  readonly live: boolean
  readonly hasDraft: boolean
  readonly saving: boolean
  readonly submitting: boolean
  readonly onNext: () => void
  readonly onSaveDraft: () => void
  /** The last step's own button: Submit for Review, or Save changes for a published widget. */
  readonly onFinish: () => void
}

const Working = () => <Loader2 className="w-4 h-4 animate-spin" />

/** The publish wizard's buttons, but for Back. */
export function WizardActions({ last, live, hasDraft, saving, submitting, onNext, onSaveDraft, onFinish }: WizardActionsProps) {
  const busy = saving || submitting
  const FinishIcon = live ? Save : Send
  return (
    <div className="flex items-center gap-3">
      {hasDraft && !live && (
        <Button
          variant={last ? 'outline' : 'ghost'}
          onClick={onSaveDraft}
          disabled={busy}
          className={cn('gap-1.5', !last && 'text-muted-foreground')}
        >
          {saving ? <Working /> : <Save className="w-4 h-4" />}
          Save Draft
        </Button>
      )}
      {last ? (
        <Button onClick={onFinish} disabled={busy} className="gap-1.5">
          {(live ? saving : submitting) ? <Working /> : <FinishIcon className="w-4 h-4" />}
          {live ? 'Save changes' : 'Submit for Review'}
        </Button>
      ) : (
        <Button onClick={onNext} disabled={saving} className="gap-1.5">
          {saving ? <Working /> : <>Next<ChevronRight className="w-4 h-4" /></>}
        </Button>
      )}
    </div>
  )
}
