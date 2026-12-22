# Models: the closed field, the popup and the several-at-once form

PRD-287 §4.4 (US-302). One component replaces every model picker in the app. It reads one route,
`GET /api/marketplace/llm/catalog` (§4.3), through `apiClient`; search, filters and paging run on the
server, sixty models at a time.

## Using it on a screen

The field takes the pair every model save stores today, and hands back the same pair, so a screen
swaps its dropdown for the field without changing its save.

```tsx
import { ModelField } from '@/components/models/model-field'

<Label>AI Model</Label>
<ModelField
  label="AI Model"
  purpose="agent"                      // 'auto' for Auto's seat, 'list' to read
  value={{ model_id: config.model_id, provider: config.provider }}
  onChange={(modelId, servingProvider) => {
    update('model_id', modelId)
    update('provider', servingProvider)
  }}
/>
```

Optional props, for what only the screen knows:

| Prop | When |
|---|---|
| `followsInstallDefault` | Auto has no model of its own and follows the install's default. |
| `setByInstall` | The install chose the model: the field is not changeable and says so. |
| `disabled` | The person may not change it (a viewer). |

The several-at-once form (the owner's limit list, the allowed-model lists, the cost comparison):

```tsx
import { ModelMultiPicker } from '@/components/models/model-multi-picker'

<ModelMultiPicker
  label="Models to compare"
  purpose="list"
  max={4}
  value={routes}                       // { model_id, provider }[]
  onChange={setRoutes}
/>
```

Adding to a list (Settings → Models, the owner's limit), `hide` leaves out the routes already on it,
and `tickableReason` names a reason code that does not bar ticking here (`outside_limit`: adding a
model to the list is how a model outside the limit comes in):

```tsx
<ModelMultiPicker label="Models to add to the list" purpose="list" value={routes} onChange={setRoutes}
  hide={listed} tickableReason="outside_limit" />
```

Both need a `QueryClientProvider` and the `WorkspaceProvider` (they read the workspace's role).

## Files

| File | What it is |
|---|---|
| `model-types.ts` | The read's types (mirrors `LLMModelOut`, `ProviderGroupOut`, `CatalogOut`), the route pair, the filters. Reason and note codes are an open set. |
| `catalog-query.ts` | The route, the page size (60), the query key prefix `MODEL_CATALOG_KEY`, the request's parameters. |
| `use-model-catalog.ts` | The popup's read: one purpose, a term, the filters, pages of sixty and more on request. |
| `use-current-model.ts` | The field's read: the stored model by name on its provider; found, missing (retired or outside the lock), loading, failed. Under the owner's limit a model off the list is read again as `purpose=list` sees it, so it is found with `outside_limit` and the server's sentence. A found model the fallback serves (`served_by`, R6) carries that provider's label from the same answer. |
| `use-key-permission.ts` | May this person add a key: `yes` (owner or admin), `no`, `unknown` while loading, `install` where the install keeps keys to itself (`workspace_keys`, D14). |
| `group-models.ts` | The models grouped by serving provider: callable first, closed last, the suggested model first in its group. |
| `model-facts.ts` | A model's facts, worded (D7): size, price, what it accepts, what it can do. |
| `model-copy.ts` | Every label and sentence. Who pays in R5's words. Where the server sends a sentence, the screens show it. |
| `field-view.ts` | What the field says: name, serving provider, who pays, and its state. Named states come first, then the sentence: "Outside the limit.", "Key refused." (the server's `key_refused`, or the group's key refused), "Retired." (not listed). A model whose own provider alone bars it and that the fallback serves reads "Running through OpenRouter (no OpenAI key)." and shows no problem. |
| `model-field.tsx` | The closed field: a labelled button that opens the popup. |
| `model-popup.tsx` | The popup: a band when the model in use cannot run, then the list. |
| `use-model-browser.ts` | The list's state: search (debounced), filters, "Show models without tool calling", open groups, the view. |
| `model-browser.tsx` | Switches between the list, a model's details and the key form. |
| `browser-footer.tsx` | The footer: "Show models without tool calling", the install lock's line, and the limit's line with "Change the list" for an owner or admin. |
| `model-list.tsx` | Search, filters, count, groups, "Show more", footer; the arrow keys walk the rows. |
| `catalog-filters.tsx` | The filter pills: accepts, can, who pays, only what can run now. |
| `provider-group.tsx` | One provider's group; its header toggles it and announces its state. |
| `closed-group.tsx` | A provider with no working key, once its group is opened: the reason, what a key would add, Add a key or the ask line. |
| `reason-words.ts` | Why a provider or a model cannot be used: the server's sentence, except inside Settings, where "Add one in Settings" reads "No key yet". |
| `model-row.tsx` | One model: pick button (popup) or tick box (several-at-once), suggested mark, note, reason, Details. |
| `model-details.tsx` | A model's details, facts only. |
| `popup-key-form.tsx` | Add a key inside the popup: Settings' `ApiKeyForm` for the closed provider. |
| `key-card/` | The one key card (PRD-287 D12): onboarding's power-up, the trial-ended banner and Auto's `model_key@1` card in chat. The key form's fields and `useAddApiKey`, fixed to a provider or with the provider picker; the follow-up in place after a pass. |
| `model-multi-picker.tsx` | The several-at-once form. |
| `allowed-models-field.tsx` | An allowed-model list on a screen (D15: a lean agent's, a server key's): the list, and "Choose models" opening the several-at-once form in place, loaded only then. |
| `pick-scope.ts` | What the several-at-once form offers when adding to a list: `hide` and `tickableReason`. |
| `pick-mode.ts` | One, many, or `READ_ONLY` (the list read in a page: Settings → Models' All models); what is picked; the arrow-key walk. |

The key form is `components/settings/api-key-form.tsx` (with `api-key-fields.tsx` and
`use-add-api-key.ts`), shared with Settings' Add key and Replace dialogs (Settings → Models). A key
that passed shows what it changed before the form closes: Auto moved or why it still needs a model, and
the agents that still cannot run with "Move them too" (`settings/models/agents/key-follow-up.tsx`, R16).

Tests are in `__tests__/`, over an apiClient double that answers the routes in their wire shapes
(`catalog-world.ts`).

## Known limits

- The server orders the list the same for every purpose: the providers the workspace can call
  first, then each provider's suggested model, then the name, then the row id (§4.3). Providers'
  models still interleave by name, so a page of sixty can hold few of one provider's models. An open
  group then says how many are not loaded yet, with a button that loads the next page.
- The field finds its model by searching for its id (200 at most). When the exact id is not in an
  answer that did not hold every match, it says it could not check the model, never "retired".

## The agent screens

The three agent screens (`components/agents/agent-model-field.tsx`) read the agent's model with
`purpose=agent`, so the field shows the agent's own state from the catalogue: no key (the server's
sentence), key refused, outside the limit, retired, running through the fallback. Settings → Models
lists every agent that cannot run, with its fix (`components/settings/models/agents/`).
