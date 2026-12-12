import localFont from 'next/font/local'

/**
 * PRD-301 §4.6 (US-203) — the fonts a Studio look may pick, beyond core's own Geist, Geist Mono and
 * Newsreader (app/core-fonts.ts): self-hosted in app/fonts/studio (OFL 1.1, SOURCES.md there) and loaded
 * with next/font/local. `preload: false`, so no page asks for any of them up front; the browser downloads a
 * face only when an element is drawn in it, which happens only while a look sets `--look-font-*` to its
 * variable (lib/studio-look/fonts.ts). A workspace on default Studio downloads nothing new.
 *
 * Each binds `--look-font-file-<id>` (lib/studio-look/fonts.ts studioFontFileVariable), the font list's id.
 * next/font requires each call's options as literals at module scope (its compiler reads them at build
 * time), so the values are written in place.
 */

const instrumentSerif = localFont({
  src: [
    { path: './fonts/studio/instrument-serif/InstrumentSerif-Regular.ttf', weight: '400', style: 'normal' },
    { path: './fonts/studio/instrument-serif/InstrumentSerif-Italic.ttf', weight: '400', style: 'italic' },
  ],
  variable: '--look-font-file-instrument-serif',
  display: 'swap',
  preload: false,
})

const bricolageGrotesque = localFont({
  src: [{ path: './fonts/studio/bricolage-grotesque/BricolageGrotesque96ptExtraBold-Bold.ttf', weight: '700', style: 'normal' }],
  variable: '--look-font-file-bricolage-grotesque',
  display: 'swap',
  preload: false,
})

const outfit = localFont({
  src: [
    { path: './fonts/studio/outfit/Outfit-SemiBold.ttf', weight: '600', style: 'normal' },
    { path: './fonts/studio/outfit/Outfit-Bold.ttf', weight: '700', style: 'normal' },
  ],
  variable: '--look-font-file-outfit',
  display: 'swap',
  preload: false,
})

const nunito = localFont({
  src: [
    { path: './fonts/studio/nunito/Nunito-Regular.ttf', weight: '400', style: 'normal' },
    { path: './fonts/studio/nunito/Nunito-Bold.ttf', weight: '700', style: 'normal' },
    { path: './fonts/studio/nunito/Nunito-ExtraBold.ttf', weight: '800', style: 'normal' },
  ],
  variable: '--look-font-file-nunito',
  display: 'swap',
  preload: false,
})

const fredoka = localFont({
  src: [{ path: './fonts/studio/fredoka/FredokaLight-SemiBold.ttf', weight: '600', style: 'normal' }],
  variable: '--look-font-file-fredoka',
  display: 'swap',
  preload: false,
})

const rajdhani = localFont({
  src: [
    { path: './fonts/studio/rajdhani/Rajdhani-Medium.ttf', weight: '500', style: 'normal' },
    { path: './fonts/studio/rajdhani/Rajdhani-SemiBold.ttf', weight: '600', style: 'normal' },
    { path: './fonts/studio/rajdhani/Rajdhani-Bold.ttf', weight: '700', style: 'normal' },
  ],
  variable: '--look-font-file-rajdhani',
  display: 'swap',
  preload: false,
})

const chakraPetch = localFont({
  src: [
    { path: './fonts/studio/chakra-petch/ChakraPetch-Medium.ttf', weight: '500', style: 'normal' },
    { path: './fonts/studio/chakra-petch/ChakraPetch-SemiBold.ttf', weight: '600', style: 'normal' },
  ],
  variable: '--look-font-file-chakra-petch',
  display: 'swap',
  preload: false,
})

const jetbrainsMono = localFont({
  src: [
    { path: './fonts/studio/jetbrains-mono/JetBrainsMono-Regular.ttf', weight: '400', style: 'normal' },
    { path: './fonts/studio/jetbrains-mono/JetBrainsMono-Bold.ttf', weight: '700', style: 'normal' },
  ],
  variable: '--look-font-file-jetbrains-mono',
  display: 'swap',
  preload: false,
})

/** The classes that define every `--look-font-file-<id>`, for <html>. */
export const STUDIO_FONT_VARIABLE_CLASSES: readonly string[] = [
  instrumentSerif.variable,
  bricolageGrotesque.variable,
  outfit.variable,
  nunito.variable,
  fredoka.variable,
  rajdhani.variable,
  chakraPetch.variable,
  jetbrainsMono.variable,
]
