'use client'

/**
 * The words of one chat message: markdown, with its images in a gallery below.
 *
 * Every chunk of a reply brings the whole text again, and drawing it parses all of it and colours its code blocks. So
 * while the reply is being written the words are drawn at most once every DRAW_EVERY_MS, with whatever has arrived by
 * then. The last words are never held back: once the reply is done its full text is drawn at once.
 */
import { memo, useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { chatMarkdownComponents } from './markdown-components'
import { ImageGallery, type ChatImage } from './image-gallery'

/** The time between two draws of a reply being written: short enough to read as typing. */
export const DRAW_EVERY_MS = 80

const IMAGE_RE = /!\[([^\]]*)\]\(([^)]+)\)/g
// @tailwindcss/typography is not installed, so dark-tone prose variants here would generate no rule.
const PROSE_CLASS = "prose prose-sm md:prose-base max-w-none space-y-3 break-words [overflow-wrap:anywhere] prose-headings:text-foreground prose-p:text-foreground prose-a:text-primary"
const REMARK_PLUGINS = [remarkGfm]

/** The text without its images, and the images. */
function extractImages(content: string): { text: string; images: ChatImage[] } {
  const images = Array.from(content.matchAll(IMAGE_RE), ([, alt, src]) => ({ src, alt: alt || 'Generated image' }))
  return { text: content.replace(IMAGE_RE, '').trim(), images }
}

const DrawnText = memo(function DrawnText({ text }: { text: string }) {
  const { text: words, images } = extractImages(text)
  return (
    <>
      {words && (
        <ReactMarkdown remarkPlugins={REMARK_PLUGINS} className={PROSE_CLASS} components={chatMarkdownComponents}>
          {words}
        </ReactMarkdown>
      )}
      {images.length > 0 && <ImageGallery images={images} />}
    </>
  )
})

/**
 * `text` as it should be on screen now. The wait runs from the last draw, not from the last chunk, so a stream that
 * never pauses still moves on screen.
 */
function usePacedText(text: string, streaming: boolean): string {
  const [drawn, setDrawn] = useState(text)
  const drawnAt = useRef(Number.NEGATIVE_INFINITY)
  useEffect(() => {
    if (text === drawn) return
    const draw = () => {
      drawnAt.current = performance.now()
      setDrawn(text)
    }
    const wait = streaming ? drawnAt.current + DRAW_EVERY_MS - performance.now() : 0
    if (wait <= 0) {
      draw()
      return
    }
    const timer = setTimeout(draw, wait)
    return () => clearTimeout(timer)
  }, [text, drawn, streaming])
  return streaming ? drawn : text
}

export interface ReplyTextProps {
  readonly text: string
  /** The reply is still being written. */
  readonly streaming: boolean
}

export function ReplyText({ text, streaming }: ReplyTextProps) {
  return <DrawnText text={usePacedText(text, streaming)} />
}
