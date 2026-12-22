import { expect, type Locator, type Page } from '@playwright/test'
import { answerDocuments } from './knowledge'
import { answerMarketplace } from './marketplace'
import type { SamplePage } from './open-page'
import { answerTools } from './tools'
import { answerActivity, answerAssignments, answerDeliverables } from './work'

// PRD-315 package 4: what a person opens a page for is the first thing on it. Each page here has one main list,
// and the sample data fills it.

export interface MainListPage extends SamplePage {
  /** The first item of the page's main list. */
  readonly firstItem: (page: Page) => Locator
}

function mainListPage(page: Omit<MainListPage, 'expectDrawn'>): MainListPage {
  return { ...page, expectDrawn: (opened) => expect(page.firstItem(opened)).toBeAttached() }
}

export const MAIN_LIST_PAGES: readonly MainListPage[] = [
  mainListPage({
    name: 'activity', title: 'Activity', path: '/command-center/activity', giveData: answerActivity,
    firstItem: (page) => page.getByTestId('activity-group').first(),
  }),
  mainListPage({
    name: 'deliverables', title: 'Deliverables', path: '/deliverables', giveData: answerDeliverables,
    firstItem: (page) => page.getByTestId('deliverable').first(),
  }),
  mainListPage({
    name: 'tools-list', title: 'Tools', path: '/tools', giveData: answerTools,
    firstItem: (page) => page.getByTestId('your-apps').getByTestId('connected-app-card').first(),
  }),
  mainListPage({
    name: 'marketplace', title: 'Marketplace', path: '/marketplace', giveData: answerMarketplace,
    firstItem: (page) => page.getByTestId('storefront-hero'),
  }),
  mainListPage({
    name: 'assignments-playbooks', title: 'Assignments, Playbooks', path: '/assignments', giveData: answerAssignments,
    firstItem: (page) => page.locator('.pb-card').first(),
  }),
  mainListPage({
    name: 'assignments-missions', title: 'Assignments, Missions', path: '/assignments?tab=missions', giveData: answerAssignments,
    firstItem: (page) => page.locator('.mis-row').first(),
  }),
  mainListPage({
    name: 'documents', title: 'Knowledge Base, Documents', path: '/documents', giveData: answerDocuments,
    firstItem: (page) => page.getByTestId('library-document').first(),
  }),
  mainListPage({
    name: 'agents', title: 'Agents', path: '/agents', giveData: async () => {},
    firstItem: (page) => page.getByTestId('agent-roster').getByTestId('agent-card').first(),
  }),
]
