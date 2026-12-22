/**
 * PRD-288 §11.4 and PRD-300 §5.2 — the limits of the catalogue the editor keeps to, so a button that would pass
 * one is disabled. The server checks them again. A row (`Columns`) holds 2 to 4 parts since PRD-300 (D14).
 */
export const MAX_COMPONENTS = 40
export const MAX_STACK_CHILDREN = 20
export const MIN_STACK_CHILDREN = 1
export const MAX_COLUMNS_CHILDREN = 4
export const MIN_COLUMNS_CHILDREN = 2
export const MAX_TILES = 8
export const MIN_TILES = 1
export const MAX_LIST_COLUMNS = 8
export const MIN_LIST_COLUMNS = 1
export const MAX_LIST_FILTERS = 6
export const MAX_HEADING_LENGTH = 120
export const MAX_TEXT_LENGTH = 2000
export const MAX_TILE_LABEL_LENGTH = 60
export const ROOT_ID = 'root'
export const MAX_ID_LENGTH = 32
