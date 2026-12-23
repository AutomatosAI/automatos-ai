/**
 * PRD-301 — the React Query keys of Studio's look. A save invalidates STUDIO_LOOK_QUERY_KEY, which
 * also covers the resolved look the page paints from, so the page repaints after every save.
 */
export const STUDIO_LOOK_QUERY_KEY = ['studio-look'] as const
export const RESOLVED_STUDIO_LOOK_QUERY_KEY = ['studio-look', 'resolved'] as const
