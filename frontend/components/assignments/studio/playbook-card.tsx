'use client'

import { Clock, Hand, Zap as TriggerZap, BookMarked } from 'lucide-react'

import { PlaybookActions, runCountOf, type PlaybookActionHandlers } from './playbook-actions'
import { describeTrigger } from './playbook-trigger'

export interface PlaybookLike {
  id?: string | number
  template_id?: string
  name?: string
  description?: string | null
  icon?: string | null
  category?: string | null
  use_count?: number | null
  execution_count?: number | null
  success_rate?: number | null
  is_featured?: boolean
  steps?: unknown[] | null
  /**
   * Backend shape (orchestrator core.models.WorkflowTemplate):
   *   { type: 'manual' | 'cron' | 'trigger',
   *     cron_expression?: string,
   *     timezone?: string,  // the zone it runs in; none is UTC
   *     enabled?: boolean,  // false: switched off, its time kept
   *     trigger_config?: { event?: string; webhook_id?: string } }
   */
  schedule_config?: {
    type?: string
    cron_expression?: string
    timezone?: string | null
    enabled?: boolean
    trigger_config?: { event?: string; webhook_id?: string } | null
  } | null
  trigger_type?: string | null
  /** Whether the timer runs (on, off, held or unpaid), as the server answers it; null without a timer. */
  schedule_state?: string | null
  /** Why a held or unpaid timer does not run. */
  schedule_note?: string | null
  /** A platform Playbook: it can be run and viewed, never edited or deleted. */
  is_system?: boolean
}

interface PlaybookCardProps {
  playbook: PlaybookLike
  onRun: (p: PlaybookLike) => void
  /** The footer's buttons: Details, the latest run, Edit, Delete and Run. */
  actions: PlaybookActionHandlers
}

/**
 * One Playbook in the Studio library's grid. Clicking the card opens its Run
 * dialog; the footer holds the rest of its actions. The card is a container,
 * not a button, because a button may not hold the footer's buttons.
 */
export function PlaybookCard({ playbook, onRun, actions }: PlaybookCardProps) {
  const trig = describeTrigger(playbook)
  const TrigIcon = trig.kind === 'cron' ? Clock : trig.kind === 'trigger' ? TriggerZap : Hand

  const runs = runCountOf(playbook)
  // Only show success when there's data behind it. The backend defaults
  // success_rate to 0.0, so an unrun playbook always reads "0%" — that's
  // noise, not signal. Require at least one run.
  const showSuccess = runs > 0 && playbook.success_rate != null
  const success = playbook.success_rate ?? 0
  const steps = playbook.steps?.length ?? 0
  const featured = !!playbook.is_featured

  return (
    <div className={`pb-card ${featured ? 'featured' : ''}`}>
      <button type="button" className="pb-open" onClick={() => onRun(playbook)}>
        <div className="head">
          <span className="ic">
            <BookMarked style={{ width: 16, height: 16, strokeWidth: 1.7 }} />
          </span>
          <span className="nm">{playbook.name || 'Untitled playbook'}</span>
        </div>
        {featured && <span className="badge-feat">★ Featured</span>}
        {playbook.description && <div className="desc">{playbook.description}</div>}
        {playbook.schedule_note && (
          // The way out is the end of the sentence, so it is never cut short as a description is.
          <div className="desc" style={{ WebkitLineClamp: 'none' }}>{playbook.schedule_note}</div>
        )}
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <span className="trigger">
            <TrigIcon style={{ width: 10, height: 10 }} />
            {trig.label}
          </span>
          {playbook.category && (
            <span
              style={{
                marginLeft: 'auto',
                fontFamily: 'var(--font-geist-mono, monospace)',
                fontSize: 9.5,
                color: 'var(--fg-3)',
                textTransform: 'uppercase',
                letterSpacing: '0.06em',
              }}
            >
              {playbook.category}
            </span>
          )}
        </div>
        <div className="stats">
          <div>
            <span className="l">Steps</span>
            <span className="v">{steps}</span>
          </div>
          <div>
            <span className="l">Runs</span>
            <span className="v">{runs}</span>
          </div>
          {showSuccess && (
            <div style={{ marginLeft: 'auto', alignItems: 'flex-end' }}>
              <span className="l">Success</span>
              <span
                className="v"
                style={{
                  color:
                    success >= 99
                      ? 'hsl(82 50% 22%)'
                      : success >= 95
                      ? 'hsl(38 78% 27%)'
                      : 'hsl(var(--accent))',
                }}
              >
                {Math.round(success)}%
              </span>
            </div>
          )}
        </div>
      </button>
      <PlaybookActions playbook={playbook} handlers={actions} />
    </div>
  )
}
