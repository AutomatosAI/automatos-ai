/**
 * PRD-291 §4.10 — the links a menu draws for core's served entries: each entry, then its
 * sub-entries under it (drawn while closed too, `hidden`, so the chevron's `aria-controls` always
 * names them). An entry's own link goes to its first sub-entry, which for Agent Management and
 * Knowledge Base is the entry's own address.
 */
import { AGENTS_CHILDREN, KB_CHILDREN } from '@/lib/menu/__tests__/menu-fixture'

const SUB_ENTRY_HREFS: Readonly<Record<string, readonly string[]>> = {
  '/agents': AGENTS_CHILDREN.map((child) => child.href),
  '/documents': KB_CHILDREN.map((child) => child.href),
}

/** `entryHrefs` (the fixture's top-level addresses, in order) with each entry's sub-entry links after it. */
export function withSubEntryHrefs(entryHrefs: readonly string[]): string[] {
  return entryHrefs.flatMap((href) => [href, ...(SUB_ENTRY_HREFS[href] ?? [])])
}
