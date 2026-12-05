/**
 * PRD-293 US-406 — the render helper of the Settings → Modules section tests. Each test file mocks
 * `next/navigation` with `nav` (its own hoisted object), so a test opens a module by setting `nav.search`.
 */
import { renderWithQuery } from '@/components/settings/modules/__tests__/modules-fixtures'

import { ModulesSection } from '../modules-section'

export interface RenderModulesOptions {
  readonly isOperator?: boolean
  readonly readOnly?: boolean
}

/** The section as the shell draws it, under a fresh query client the test can spy on. */
export function renderModules({ isOperator = false, readOnly = false }: RenderModulesOptions = {}) {
  return renderWithQuery(<ModulesSection isOperator={isOperator} readOnly={readOnly} />)
}

/** The address an opened module's link points at. */
export function openSearch(moduleId: string): string {
  return `open=${encodeURIComponent(moduleId)}`
}
