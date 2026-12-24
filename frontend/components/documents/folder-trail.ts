/** The folders from a drive's root to the one on screen: what the path shows and what Up goes back through. */

export interface TrailFolder {
  readonly name: string
  readonly path: string
}

export const DRIVE_ROOT: TrailFolder = { name: 'Root', path: '/' }

/** The name of a chosen folder known only by its id. */
export const CHOSEN_FOLDER = 'Chosen folder'

/**
 * The way to the folder a drive opens on. A path is written out folder by folder. Some drives (Google Drive) know a
 * folder by an id, which says neither its name nor its parents: it stands directly under the root.
 */
export function trailTo(folder: string | undefined): readonly TrailFolder[] {
  if (!folder || folder === DRIVE_ROOT.path) return [DRIVE_ROOT]
  if (!folder.startsWith('/')) return [DRIVE_ROOT, { name: CHOSEN_FOLDER, path: folder }]
  const names = folder.split('/').filter(Boolean)
  return [DRIVE_ROOT, ...names.map((name, i) => ({ name, path: `/${names.slice(0, i + 1).join('/')}` }))]
}
