/** PRD-316 §4.3 — a line of a change cannot pass for something else. */
import { expect, it } from 'vitest'

import { diffLines } from '../diff'

const kinds = (diff: string) => diffLines(diff).map((line) => line.kind)

it('tells names and places from what comes and goes', () => {
  expect(kinds('--- a/x.yaml\n+++ b/x.yaml\n@@ -3 +3 @@\n-replicas: 4\n+replicas: 12\n')).toEqual(['place', 'place', 'place', 'removed', 'added'])
})

it('counts a hunk, so a line that looks like a name is still what it is', () => {
  const diff = '--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n a\n--- old note\n+++ replicas: 900\n b\n--- a/y\n+++ b/y\n@@ -0,0 +1 @@\n+@@ -1 +1 @@'
  expect(kinds(diff)).toEqual(['place', 'place', 'place', 'same', 'removed', 'added', 'same', 'place', 'place', 'place', 'added'])
})

it('counts the mark for a missing last newline on neither side', () => {
  const diff = '--- a/x\n+++ b/x\n@@ -1 +1,2 @@\n-a\n\\ No newline at end of file\n+a\n+++ replicas: 900\n\\ No newline at end of file'
  expect(kinds(diff)).toEqual(['place', 'place', 'place', 'removed', 'place', 'added', 'added', 'place'])
})

it('keeps every line, in order, and reads text that is no diff by its marks', () => {
  const text = 'scale payments\n+ replicas 12\n- replicas 4\n\nend'
  expect(diffLines(text).map((line) => line.text).join('\n')).toBe(text)
  expect(kinds(text)).toEqual(['same', 'added', 'removed', 'same', 'same'])
})
