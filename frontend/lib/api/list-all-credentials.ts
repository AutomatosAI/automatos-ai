/**
 * PRD-318 US-204.1 — Shared paginated credential loader.
 * Reads every matching credential page-by-page so pickers never truncate at the server's
 * default 20-row page size. Throws if the server answers something other than a list.
 */
import { listCredentials, type Credential } from './credentials'

const CREDENTIAL_PAGE_SIZE = 100

export async function listAllCredentials(params?: {
  credential_type_id?: number
  environment?: string
  active_only?: boolean
  tags?: string
  search?: string
}): Promise<Credential[]> {
  let rows: Credential[] = []
  for (let skip = 0; ; ) {
    const page = await listCredentials({ ...params, skip, limit: CREDENTIAL_PAGE_SIZE })
    const items = Array.isArray(page) ? page : page?.items
    if (!Array.isArray(items)) {
      throw new Error('Unexpected answer from the credentials list')
    }
    rows = [...rows, ...items]
    const total = Array.isArray(page)
      ? items.length
      : typeof page.total === 'number' && Number.isFinite(page.total)
        ? page.total
        : null
    if (
      items.length === 0
      || Array.isArray(page)
      || (total !== null ? rows.length >= total : items.length < CREDENTIAL_PAGE_SIZE)
    ) {
      return rows
    }
    skip += items.length
  }
}
