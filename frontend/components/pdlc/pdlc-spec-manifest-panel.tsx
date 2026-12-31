'use client'

import type { PdlcChangeProof } from '@/lib/api/pdlc'
import { ContextManifestSection, LivingSpecSection } from './pdlc-spec-manifest-parts'

/** PRD-325 Wave 1: Living Spec traceability & Progressive-Disclosure Context Manifest panel. */
export function PdlcSpecManifestPanel({ proof }: { proof: PdlcChangeProof }) {
  const spec = proof.spec ?? null
  const manifests = proof.context_manifests ?? []
  const hasContent = spec !== null || manifests.length > 0

  return (
    <section
      id="spec"
      aria-label="Living Spec and Context Manifest"
      data-testid="pdlc-spec-manifest-panel"
      className="scroll-mt-6 rounded-xl border border-border bg-card p-5 space-y-4"
    >
      <h2 className="text-base font-semibold text-foreground">Living Spec &amp; Context Manifest</h2>
      {!hasContent ? (
        <p data-testid="pdlc-spec-manifest-empty" className="text-sm text-muted-foreground">
          No Living Spec or Context Manifest was recorded for this run (legacy pre-PRD-325 run or unattached interview).
        </p>
      ) : (
        <>
          {spec && <LivingSpecSection spec={spec} />}
          {manifests.length > 0 && <ContextManifestSection manifests={manifests} />}
        </>
      )}
    </section>
  )
}
