import type { ReactNode } from 'react'
import { ThemeSlot } from '@/components/theme-host/theme-slot'

/** The route a theme's knowledge page is registered on (registerPage, plan §2.6 Q3: knowledge, D0). */
const DOCUMENTS_ROUTE = '/documents'

/**
 * PRD-261 A-04d — the Knowledge page (/documents) through ThemeSlot. A theme that registers a
 * /documents page draws it instead at its width. The core page reads no query parameter, so no
 * link keeps it. With no theme, or a theme that registers no /documents page, the core page
 * renders unchanged.
 *
 * PRD-291 §4.10 — the sections' addresses under it (/documents/database and the others,
 * [...section]/page.tsx) are wrapped too, but a page entry matches its route's segments exactly
 * (routeMatches in components/theme-host/theme-slot.tsx), so a theme's /documents page draws on
 * /documents only and those addresses always draw the core page, inside the theme's frame.
 */
export default function DocumentsLayout({ children }: { children: ReactNode }) {
  return <ThemeSlot page={DOCUMENTS_ROUTE}>{children}</ThemeSlot>
}
