'use client'

import type { PdlcChangeProof } from '@/lib/api/pdlc'
import { ScorecardAlerts, ScorecardHeader, ScorecardKpiGrid } from './pdlc-scorecard-parts'

/** PRD-325 Wave 2: Verification Scorecard, SEC-08 integrity, attestation, and speed/cost panel. */
export function PdlcScorecardPanel({ proof }: { proof: PdlcChangeProof }) {
  const scorecard = proof.scorecard ?? null

  return (
    <section
      id="scorecard"
      aria-label="Verification Scorecard"
      data-testid="pdlc-scorecard-panel"
      className="scroll-mt-6 rounded-xl border border-border bg-card p-5 space-y-4"
    >
      {!scorecard ? (
        <>
          <h2 className="text-base font-semibold text-foreground">Verification Scorecard</h2>
          <p data-testid="pdlc-scorecard-empty" className="text-sm text-muted-foreground">
            No Verification Scorecard was recorded for this run (legacy pre-PRD-325 run).
          </p>
        </>
      ) : (
        <>
          <ScorecardHeader scorecard={scorecard} />
          <ScorecardAlerts scorecard={scorecard} />
          <ScorecardKpiGrid scorecard={scorecard} />
        </>
      )}
    </section>
  )
}
