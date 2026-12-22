/**
 * PRD-288 Wave 1 — the render helper and the server's answers for the Settings › Modules tests.
 * The rows are lib/modules/__tests__/module-row-fixture.ts's (§9.3's example row).
 */
import { render } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import type { ReactElement } from 'react'

/** A key secret that is plainly not one (the api-keys tests' 'minted-in-the-test' style). */
export const SECRET = 'module-secret-minted-in-the-test'

/** The error apiClient throws for a refusal: the status and the parsed body ride it (lib/api-client.ts httpErrorOf). */
export function refusal(status: number, detail: string): Error {
  return Object.assign(new Error(detail), { status, body: { detail } })
}

/** `ui` under a fresh query client (no retries), which the test can spy on. */
export function renderWithQuery(ui: ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } })
  const view = render(<QueryClientProvider client={client}>{ui}</QueryClientProvider>)
  return { client, ...view }
}
