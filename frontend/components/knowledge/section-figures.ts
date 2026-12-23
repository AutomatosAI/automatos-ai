/**
 * PRD-315 6.10: what the slim line above each Knowledge section says. The sections' own data in, the figures out, in
 * the words the tiles had.
 */
import type { Figure } from '@/components/shared/figure-line'

interface ProjectFigures {
  readonly total_files: number
  readonly total_symbols: number
  /** An older index has none. */
  readonly total_relationships?: number | null
}

interface ExtractedFigures {
  readonly total_items: number
  readonly by_type?: Readonly<Record<string, number>> | null
}

interface ExampleFigures {
  readonly total_examples: number
  readonly verified_count: number
  readonly unverified_count: number
  readonly auto_generated_count: number
}

function counted(count: number, one: string, many: string): Figure {
  return { value: count.toLocaleString(), words: count === 1 ? one : many }
}

const sumOf = (counts: ReadonlyArray<number | null | undefined>): number => counts.reduce<number>((sum, count) => sum + (count ?? 0), 0)

/** CodeGraph: every project's index, added up. */
export function codeFigures(projects: readonly ProjectFigures[]): Figure[] {
  return [
    counted(projects.length, 'project', 'projects'),
    counted(sumOf(projects.map((project) => project.total_files)), 'file indexed', 'files indexed'),
    counted(sumOf(projects.map((project) => project.total_symbols)), 'function or class', 'functions and classes'),
    counted(sumOf(projects.map((project) => project.total_relationships)), 'connection between them', 'connections between them'),
  ]
}

/** What was taken out of the documents besides their text. */
export function extractedFigures({ total_items: items, by_type: kinds }: ExtractedFigures): Figure[] {
  return [
    counted(items ?? 0, 'item', 'items'),
    counted(kinds?.table ?? 0, 'table', 'tables'),
    counted(kinds?.image ?? 0, 'image', 'images'),
    counted(kinds?.formula ?? 0, 'formula', 'formulas'),
  ]
}

/** The questions with their SQL that an agent learns a database from. "Golden SQL" is what the list calls a checked one. */
export function exampleFigures(stats: ExampleFigures): Figure[] {
  return [
    counted(stats.total_examples, 'example', 'examples'),
    { ...counted(stats.verified_count, 'golden SQL', 'golden SQL'), tone: 'text-warning' },
    counted(stats.unverified_count, 'unverified', 'unverified'),
    counted(stats.auto_generated_count, 'auto-generated', 'auto-generated'),
  ]
}

interface DriveFile {
  readonly is_synced: boolean
  readonly chunk_count: number
}

/** The files of the drive's folder on screen, and how much of them agents can search. */
export function folderFigures(files: readonly DriveFile[]): Figure[] {
  const synced = files.filter((file) => file.is_synced).length
  return [
    counted(files.length, 'file', 'files'),
    counted(synced, 'synced', 'synced'),
    { ...counted(files.length - synced, 'pending', 'pending'), tone: synced < files.length ? 'text-warning' : undefined },
    counted(sumOf(files.map((file) => file.chunk_count)), 'chunk', 'chunks'),
  ]
}
