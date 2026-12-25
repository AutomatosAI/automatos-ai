'use client'

/**
 * PRD-251B US-B301 — the brand kit's basics as the Brand kit tab edits them (it replaces
 * the BrandKitDialog): the kit loaded from GET /api/documents/brand-kit with the D5 fields
 * filled in, the prefill suggestions, the logo, the logo mark and the logo's variants, the
 * colour roles (PRD-255), and Save (PUT /api/documents/brand-kit). `boardVersion` counts the
 * changes the page has stored (a save, an image or a font file uploaded or removed, a
 * colour role reset): after each, the brand board (PRD-255 US-010) reads the kit's stamp again
 * (F372; changes made elsewhere reach it through the stamp alone). F372 too: every save carries
 * the stamp the page loaded (`sync`, use-kit-sync.ts), and `reload` reads the kit again.
 * PRD-315 6.7: `stored` is the kit as the server last held it, so each card of the page can say
 * whether it holds a change not saved yet (brand-kit-card-ids.ts).
 */
import { useCallback, useEffect, useRef, useState } from 'react'
import { toast } from 'sonner'

import { templateBlocksApi } from '@/components/documents/blocks/api'
import { useUploadedFontFaces } from '@/components/documents/blocks/BrandKitFonts'
import { toneWordsFrom, toneWordsProblem } from '@/components/documents/blocks/BrandKitSocial'
import type { BrandKit, BrandPaletteRole, BrandSuggestions } from '@/components/documents/blocks/types'
import { roleErrorsFrom, saveErrorMessage, type RoleErrors } from './save-errors'
import { useBrandImages } from './use-brand-images'
import { useBrandPalette } from './use-brand-palette'
import { useKitSync, type KitSync } from './use-kit-sync'

const SOURCE_LABEL: Record<string, string> = {
  business_profile: 'your business profile',
  workspace: 'your workspace name',
  user: 'your account',
}
const NO_FONTS: BrandKit['font_files'] = []

/**
 * The PRD-251 D5 fields, filled when the kit comes from a backend that predates them.
 * `social_handles` is left as the server sent it: absent while Socials is off for the
 * workspace (PRD-251B US-B106), when no handles editor shows and the save carries none.
 */
export function withD5Fields(kit: BrandKit): BrandKit {
  return {
    ...kit,
    heading_font: kit.heading_font ?? '',
    font_files: kit.font_files ?? [],
    logo_mark_url: kit.logo_mark_url ?? '',
    logo_mark_path: kit.logo_mark_path ?? '',
    voice: {
      tone: toneWordsFrom(kit.voice?.tone),
      banned_phrases: kit.voice?.banned_phrases ?? [],
      sign_off: kit.voice?.sign_off ?? '',
    },
  }
}

/**
 * PRD-255: the kit as Save sends it. GET answers every effective colour role, the derived
 * ones too; sending those back would store them as set, and they would stop following the
 * kit's colours. So only the roles marked `set` go, and `palette_source` (the server's
 * answer, not a field) stays behind.
 */
export function kitToSave(kit: BrandKit): Partial<BrandKit> {
  const { palette, palette_source: sources, ...rest } = kit
  if (!palette) return rest
  if (!sources) return { ...rest, palette }
  const set = Object.fromEntries(Object.entries(palette).filter(([role]) => sources[role as BrandPaletteRole] === 'set'))
  return { ...rest, palette: set }
}

/** Empty fields filled from what the platform already knows; a toast names where from. */
export function withSuggestions(kit: BrandKit, suggestions: BrandSuggestions): BrandKit {
  return {
    ...kit,
    name: kit.name || suggestions.name?.value || '',
    tagline: kit.tagline || suggestions.tagline?.value || '',
    logo_url: kit.logo_url || (kit.logo_path ? '' : suggestions.logo_url?.value || ''),
    company: {
      ...kit.company,
      name: kit.company.name || suggestions.company_name?.value || '',
      website: kit.company.website || suggestions.website?.value || '',
      email: kit.company.email || suggestions.email?.value || '',
    },
  }
}

/** The status of a save refused because the kit changed since the page read it (F372). */
const CONFLICT_STATUS = 409

/**
 * Save: PUT the kit with the stamp the page loaded (F372: a kit changed elsewhere since is a 409,
 * and the page offers to reload or to save over it); a refusal names the fields, and each colour
 * role it names shows under its swatch. `saveOver` sends no stamp: the owner chose to overwrite.
 */
function useKitSave(
  kit: BrandKit | null,
  blocked: boolean,
  showStoredKit: (kit: BrandKit) => void,
  setRoleErrors: (errors: RoleErrors) => void,
  sync: KitSync,
  onSaved: () => void,
) {
  const [saving, setSaving] = useState(false)
  const store = async (expected: string | undefined) => {
    if (!kit || blocked) return
    setSaving(true)
    try {
      // The stored files (logo_path and its variants, logo_mark_path, font_files) are
      // server-managed; the update route ignores them (validate_brand_kit strips them).
      const body = expected === undefined ? kitToSave(kit) : { ...kitToSave(kit), if_updated_at: expected }
      showStoredKit(withD5Fields(await templateBlocksApi.updateBrandKit(body)))
      setRoleErrors({})
      onSaved()
      toast.success('Brand kit saved')
    } catch (e: any) {
      if (e?.status === CONFLICT_STATUS) sync.setConflict(true)
      else setRoleErrors(roleErrorsFrom(e))
      toast.error(saveErrorMessage(e))
    } finally {
      setSaving(false)
    }
  }
  return { saving, save: () => store(sync.loadedStamp), saveOver: () => store(undefined) }
}

export const RELOAD_FAILED = 'Could not reload the brand kit'

/**
 * The kit read from the server into the page: on load, and again on Reload (F372). `loadError` is
 * for a page with no kit to show; a reload that fails leaves the kit and its edits, and a toast says so.
 */
function useKitLoad(showStoredKit: (kit: BrandKit) => void, showImages: (kit: BrandKit) => void) {
  const [loadError, setLoadError] = useState<string | null>(null)
  // Each load remounts the fields that keep their own typed text (the voice lists).
  const [loads, setLoads] = useState(0)
  const hasKit = useRef(false)
  const load = useCallback(async () => {
    try {
      const k = withD5Fields(await templateBlocksApi.getBrandKit())
      showStoredKit(k)
      setLoads((n) => n + 1)
      showImages(k)
      hasKit.current = true
      setLoadError(null)
    } catch (e: any) {
      const reason = e?.message || 'Failed to load brand kit'
      if (hasKit.current) toast.error(RELOAD_FAILED, { description: reason })
      else setLoadError(reason)
    }
  }, [showStoredKit, showImages])
  return { loadError, loads, load }
}

/**
 * The kit on the page and the kit as the server last held it: the two are the same after a load
 * or a save, and a change the page stores by itself (an upload, a role reset) goes into both.
 */
function useKitCopies(synced: KitSync['synced']) {
  const [kit, setKit] = useState<BrandKit | null>(null)
  const [stored, setStored] = useState<BrandKit | null>(null)
  const showStoredKit = useCallback((k: BrandKit) => { setKit(k); setStored(k); synced(k) }, [synced])
  const changeBoth = useCallback((change: (k: BrandKit) => BrandKit) => {
    setKit((k) => (k ? change(k) : k))
    setStored((k) => (k ? change(k) : k))
  }, [])
  return { kit, setKit, stored, showStoredKit, changeBoth }
}

export function useBrandKitForm() {
  const [suggestions, setSuggestions] = useState<BrandSuggestions>({})
  const [boardVersion, setBoardVersion] = useState(0)
  const sync = useKitSync()
  const { markEdited, expectOwnChange } = sync
  const { kit, setKit, stored, showStoredKit, changeBoth } = useKitCopies(sync.synced)
  const redrawBoard = useCallback(() => setBoardVersion((n) => n + 1), [])
  // A change the page stored itself (an upload, a role reset): its new stamp is the page's own.
  const ownStored = useCallback(() => { expectOwnChange(); redrawBoard() }, [expectOwnChange, redrawBoard])

  const patch = useCallback((p: Partial<BrandKit>) => { setKit((k) => (k ? { ...k, ...p } : k)); markEdited() }, [setKit, markEdited])
  const patchCompany = (p: Partial<BrandKit['company']>) => {
    setKit((k) => (k ? { ...k, company: { ...k.company, ...p } } : k))
    markEdited()
  }
  // An image or a font file is stored by the server as it is uploaded or removed: the board redraws.
  const patchStored = useCallback((p: Partial<BrandKit>) => { changeBoth((k) => ({ ...k, ...p })); ownStored() }, [changeBoth, ownStored])
  const images = useBrandImages(patchStored)
  const palette = useBrandPalette(setKit, changeBoth, ownStored, markEdited)
  useUploadedFontFaces(kit?.font_files ?? NO_FONTS)
  const { loadError, loads, load } = useKitLoad(showStoredKit, images.showStored)

  useEffect(() => {
    void load()
    templateBlocksApi.getBrandSuggestions().then((r) => setSuggestions(r.suggestions || {})).catch(() => setSuggestions({}))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const applySuggestions = () => {
    if (!kit) return
    patch(withSuggestions(kit, suggestions))
    const sources = Array.from(new Set(Object.values(suggestions).map((s) => SOURCE_LABEL[s.source] || s.source)))
    toast.success(`Filled empty fields from ${sources.join(' and ')}`)
  }

  const voiceProblem = kit ? toneWordsProblem(kit.voice.tone) : null
  const { saving, save, saveOver } = useKitSave(kit, !!voiceProblem, showStoredKit, palette.setRoleErrors, sync, redrawBoard)

  return {
    kit, stored, loadError, saving, suggestions, loads, boardVersion, ...images, palette, voiceProblem, sync,
    hasSuggestions: Object.keys(suggestions).length > 0,
    patch, patchStored, patchCompany, applySuggestions, save, saveOver, reload: load,
  }
}

export type BrandKitForm = ReturnType<typeof useBrandKitForm>
