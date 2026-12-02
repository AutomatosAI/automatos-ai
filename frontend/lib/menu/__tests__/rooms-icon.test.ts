/**
 * PRD-289 Wave 1 (US-108) — core serves Rooms with the icon name `hash` (orchestrator/services/core_menu/entries.py);
 * the browser draws lucide's Hash for it, the icon the Rooms item had before the menu was served.
 */
import { describe, expect, it } from 'vitest'
import { Box, Hash } from 'lucide-react'

import { menuIcon } from '../icons'

describe('PRD-289 — the Rooms icon', () => {
  it('maps the served name hash to Hash, not the Box a name it does not know draws', () => {
    expect(menuIcon('hash')).toBe(Hash)
    expect(menuIcon('hash')).not.toBe(Box)
  })
})
