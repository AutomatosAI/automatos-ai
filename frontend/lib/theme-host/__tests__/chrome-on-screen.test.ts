/**
 * PRD-291 §4.10 (O2) — which chrome the person sees, the one rule MainLayout, the frame slot and useSubEntriesDrawn
 * all read (chrome-on-screen.ts).
 *
 * MainLayout mounts the frame slot when the theme's layout is on OR the Studio desktop shell applies (Studio's style,
 * an installed theme's too, at 1024 px and wider), so a theme whose minWidth is above 1024 px has its frame on screen
 * between 1024 px and that width although its layout reads 'fallback' there. The frame slot draws the core's chrome
 * with no host or no active frame, and nothing while the host loads.
 */
import { describe, expect, it } from 'vitest'

import { chromeOnScreen, frameSlotDraws, shellMount, type ChromeOnScreen, type FrameHost } from '../chrome-on-screen'
import type { ThemeLayout } from '../registry-types'

const FRAME = (): null => null
const ACTIVE: FrameHost = { status: 'active', frame: FRAME }
const LOADING: FrameHost = { status: 'loading', frame: null }
const FAILED: FrameHost = { status: 'failed', frame: null }
const SAFE_MODE: FrameHost = { status: 'safe-mode', frame: null }
/** Classic and Studio with no theme: the provider is there and off. */
const OFF: FrameHost = { status: 'off', frame: null }

describe("MainLayout's choice (shellMount)", () => {
  it.each<[ThemeLayout, boolean, string]>([
    ['pending', true, 'nothing'],
    ['pending', false, 'nothing'],
    ['theme', true, 'frame-slot'],
    ['theme', false, 'frame-slot'],
    ['fallback', true, 'frame-slot'],
    ['fallback', false, 'core'],
  ])('layout %s, Studio desktop shell %s: %s', (layout, studioDesktop, mount) => {
    expect(shellMount(layout, studioDesktop)).toBe(mount)
  })
})

describe("the frame slot's choice (frameSlotDraws)", () => {
  it.each<[string, FrameHost | null, ChromeOnScreen]>([
    ['an active frame', ACTIVE, 'frame'],
    ['a host loading the theme', LOADING, 'nothing'],
    ['no theme host', null, 'core'],
    ['a failed theme', FAILED, 'core'],
    ['safe mode', SAFE_MODE, 'core'],
    ['no theme (the host is off)', OFF, 'core'],
    ['an active host with no frame', { status: 'active', frame: undefined }, 'core'],
  ])('with %s: %s', (_label, host, drawn) => {
    expect(frameSlotDraws(host)).toBe(drawn)
  })
})

describe('what the person sees (chromeOnScreen)', () => {
  it.each<[string, ThemeLayout, boolean, FrameHost | null, ChromeOnScreen]>([
    ['Classic on a desktop, no theme', 'fallback', false, OFF, 'core'],
    ['Studio on a desktop, no theme', 'fallback', true, OFF, 'core'],
    ['Studio outside the theme provider', 'fallback', true, null, 'core'],
    ["a theme at or above its minWidth", 'theme', true, ACTIVE, 'frame'],
    ["a theme between 1024 px and its minWidth (1100 px, minWidth 1280)", 'fallback', true, ACTIVE, 'frame'],
    ['a theme on a phone, below 1024 px and its minWidth', 'fallback', false, ACTIVE, 'core'],
    ['a theme whose minWidth is below 1024 px, in a window between the two', 'theme', false, ACTIVE, 'frame'],
    ['a failed theme on a desktop', 'theme', true, FAILED, 'core'],
    ['a failed theme between 1024 px and its minWidth', 'fallback', true, FAILED, 'core'],
    ['safe mode', 'theme', true, SAFE_MODE, 'core'],
    ['a theme the host is still loading', 'theme', true, LOADING, 'nothing'],
    ['a theme the host is still loading, between 1024 px and its minWidth', 'fallback', true, LOADING, 'nothing'],
    ["a theme whose width is not known yet (the server, hydration)", 'pending', true, ACTIVE, 'nothing'],
  ])('%s: %s', (_label, layout, studioDesktop, host, drawn) => {
    expect(chromeOnScreen(layout, studioDesktop, host)).toBe(drawn)
  })
})
