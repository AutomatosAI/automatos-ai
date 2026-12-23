/**
 * PRD-315 D7: money is Analytics' to show. The Command Center shows one figure of it (the cost of a request, or the
 * total for someone who added the Cost Tracker widget), and that figure opens Analytics on its costs.
 */
import { ANALYTICS_HREF } from '@/lib/command-center/number-links'

/** The tab of Analytics that holds the costs (analytics-page.tsx `COSTS_TAB`). */
export const COSTS_HREF = `${ANALYTICS_HREF}?tab=costs`
