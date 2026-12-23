'use client'

/**
 * IsItWorkingStrip — PRD-142 Wave 0 (US-007). A second cc-stats strip,
 * rendered under StatsStrip in the Command Centre, answering "is the
 * platform working?" from the real Wave 0 analytics endpoints.
 *
 * Mirrors StatsStrip's idiom exactly: label + mono value + tone + delta.
 * Honest zero/pending states — a cell shows "—" rather than fabricate a
 * signal. PRIMITIVES reads the W3-S2 /primitive-health endpoint (8 canonical
 * primitives); a primitive with no heartbeat finding renders as "awaiting
 * checks" rather than a fake green.
 *
 * PRD-185 S12: the whole strip is reachable by a workspace admin (not just
 * the super-admin) via the own-workspace analytics tier. PRD-189 S2 adds
 * COMMERCE for workspaces with a commerce sync history, PRD-196 S3 the
 * POLICY PLANE, PRD-197 S4 RETRIEVAL.
 *
 * PRD-292: the cards, their links (§4.8), their windows (§4.9) and their
 * failed-read dash (§4.7) are built in is-it-working-cells.ts. ERRORS and
 * WIDGET are read over the page's period; the others keep their own window.
 */

import {
  useWorkspaceActivation,
  useMissionSuccessRate,
  useErrorsBySubsystem,
  useWidgetEngagement,
  usePrimitiveHealth,
  useSLOs,
  useSubstrateHealth,
  useDeliverableFreshness,
  useCommerceIntegrity,
} from '@/hooks/use-analytics-api'
import { useGovernanceStatus } from '@/hooks/use-governance'

import { NumberStrip, STANDALONE_FRAME, type CardFrame } from './number-card'
import { healthCells } from './is-it-working-cells'

/** The fixed window of the health checks (SLOs, RETRIEVAL). */
const HEALTH_CHECK_WINDOW = '24h'

export function IsItWorkingStrip({ frame = STANDALONE_FRAME }: { frame?: CardFrame }) {
  const reads = {
    activation: useWorkspaceActivation(),
    mission: useMissionSuccessRate(),
    errors: useErrorsBySubsystem(frame.period),
    widget: useWidgetEngagement(frame.period),
    slos: useSLOs(HEALTH_CHECK_WINDOW),
    fresh: useDeliverableFreshness(),
    commerce: useCommerceIntegrity(),
    primitives: usePrimitiveHealth(),
    substrate: useSubstrateHealth(HEALTH_CHECK_WINDOW),
    // PRD-196 S3: the honest policy-plane on/off signal; no answer (not a
    // workspace admin, or loading) is shown muted, never a fake green.
    governance: useGovernanceStatus(),
  }
  return <NumberStrip cells={healthCells(reads, frame.period)} frame={frame} />
}
