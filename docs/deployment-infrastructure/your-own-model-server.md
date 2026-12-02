# Run agents on your own model server

Automatos can send an agent's model calls to a model server you run, such as vLLM or Ollama, when the server answers the OpenAI chat protocol. You give Automatos the server's address and, if the server needs one, a key. You then add the models the server runs, and an agent can use them. A model on your server costs 0 in Automatos. Its token counts are still recorded.

**Which editions take it**

| Edition | In Settings → Model keys | In settings on the API service |
|---|---|---|
| `local` | Yes. Any address, `http` or `https`. | Yes. |
| `enterprise` (self-hosted) | Yes, a public `https` address only. No, when the install is locked to one provider. | Yes. Any address. |
| Hosted edition | Yes, a public `https` address only. | No. |

Chat runs on your server as below. Embeddings can run on your server too, set for the whole install: see [Embeddings on your own server](#embeddings-on-your-own-server).

## Add the server in Settings → Model keys

This works on every edition. On the `enterprise` and hosted editions the address must be public: see [On a shared install](#on-a-shared-install) below.

1. Open Settings → Model keys and choose Add API Key.
2. Choose the provider "Your own model server".
3. In **Address**, type the address where your server answers the OpenAI protocol.
4. In **API Key (optional)**, type the key. Leave it empty if your server needs none.
5. Save.

Automatos keeps the address exactly as you type it. It must start with `http://` or `https://` and name a host. Do not put the key or a user name in the address. An address with a `?` or `#` part is refused.

Include `/v1` where your server needs it. Examples:

| Server | Example address |
|---|---|
| vLLM | `http://10.0.0.5:8000/v1` |
| Ollama | `http://10.0.0.5:11434/v1` |
| A server in the same network | `http://model-server:8000/v1` |

The ports above are the usual defaults of vLLM (8000) and Ollama (11434), from their public documentation. If you changed the port, use yours. The address must be reachable from the machine where the Automatos API runs, not from your browser.

**What the check does.** When you save, Automatos asks the server at that address for its list of models. It waits a short time and does not retry. If the server answers with a model list, the key is saved and active. If not, the key is saved but stays inactive, and the screen shows one sentence that says why. The sentences are in [When something goes wrong](#when-something-goes-wrong). A refused key is the only failure that is the key's fault. The others are about the address or the server.

An inactive key is not used. The **Test** button checks a key, but it does not switch an inactive one on. When the server answers again, remove the key and add it again.

If you leave the key empty, Automatos sends a placeholder value, because the protocol expects a key field. A server that needs no key ignores it.

### On a shared install

On the `enterprise` and hosted editions, the address a workspace saves is one the Automatos API will call for it, so two rules apply:

- **When you save.** The address must start with `https://`, and its name must point to a public address. Plain `http://` is refused, and so is a name that points inside a private network, to the machine itself or to a cloud metadata address. Example: `https://models.example.com/v1`.
- **On every call.** Automatos looks the name up again, checks it again and connects to exactly the address it checked. It never follows a redirect. If the name now points somewhere that is not allowed, the call is not made and the message says so.

An address saved earlier that breaks these rules is never called on these editions. The key stays saved; change its address.

A model server inside your own network cannot be reached this way. On an `enterprise` install, the operator names it for the whole install instead, as below. That setting takes any address.

**Limits on these calls.** On the `enterprise` and hosted editions, a call to a server a workspace saved is held to four limits, so one workspace's server cannot slow the others down. The operator sets them on the API service:

| Setting | Default | What it limits |
|---|---|---|
| `OWN_MODEL_WORKSPACE_CALL_MAX_SECONDS` | 1800 | The whole of one call, from connecting to the last byte of the answer. |
| `OWN_MODEL_WORKSPACE_CALL_MAX_BYTES` | 33554432 (32 MiB) | The size of one answer. |
| `OWN_MODEL_WORKSPACE_CALLS_IN_FLIGHT` | 4 | The calls one workspace may have in progress at once, on each API process. It is never more than a quarter of the threads below. |
| `OWN_MODEL_WORKSPACE_CALL_THREADS` | 16 | The threads, on each API process, that these calls share. They are separate from the threads other model calls use. |

A value that is not a whole number above zero is ignored: the default is used and the log says so.

Three more things follow from the limits:

- **A call is tried once.** Automatos does not send it a second time by itself when the server fails to answer.
- **The answer must not be compressed.** Automatos asks for an uncompressed answer and does not read one that arrives compressed anyway. If your server, or a proxy in front of it, compresses answers whatever the request asks for, turn that off for this address.
- **Test, saving a key and the Models window** use shorter limits of their own: 30 seconds and 4 MiB. The Models window lists at most 500 models.

None of these limits applies on the `local` edition, or to the install's own server (`OWN_MODEL_BASE_URL`).

## Or set it for the whole install

Set these on the API service. They apply to every workspace on the install. On an `enterprise` install this is how you use a server inside your own network, because an address saved in Settings must be public there.

| Setting | What it holds |
|---|---|
| `OWN_MODEL_BASE_URL` | The address, as above. Empty by default: the install has no server. |
| `OWN_MODEL_API_KEY` | The key, if the server needs one. Optional. |
| `OWN_MODEL_MODELS` | The models on the server, as a JSON list. |

Automatos sends `OWN_MODEL_API_KEY` to `OWN_MODEL_BASE_URL` only. It never sends it to an address that a workspace saved in Settings. The install's key comes from this setting only: Settings does not take a platform key for this provider.

`OWN_MODEL_MODELS` is read when the API starts. Each entry is an object:

| Field | Meaning | Default |
|---|---|---|
| `model_id` | The server's own name for the model. Required. | none |
| `context_window` | How many tokens the model reads. Required. | none |
| `max_output_tokens` | The most the model may write. | A quarter of `context_window`, at most 4,096 |
| `supports_functions` | `true` if the model can use tools. | `true` |
| `supports_vision` | `true` if the model can read images. | `false` |

Example:

```json
[
  {
    "model_id": "gpt-oss-20b",
    "context_window": 131072,
    "max_output_tokens": 8192
  },
  {
    "model_id": "meta-llama/Llama-3.3-70B",
    "context_window": 32767,
    "supports_functions": true,
    "supports_vision": false
  }
]
```

Set it as one line in the environment, for example `OWN_MODEL_MODELS='[{"model_id":"gpt-oss-20b","context_window":131072}]'`.

What happens to a bad entry:

- A list that is not valid JSON, or is not a list: nothing changes. The models the install already has stay as they are. A warning is written to the log.
- One entry that is not an object, has no usable name, has a wrong value, or is too small (see [The smallest size supported](#the-smallest-size-supported)): that entry is skipped and a warning gives the reason. The other entries are used.
- A name listed twice: the first entry is used.
- A name that a workspace already added to its own server: skipped.
- A model you remove from the list is set inactive. It is not deleted.

Each model in the list is made available to every active workspace.

## Add your models

Automatos does not add models by itself. You choose which models to use, and you say how big each one is.

Find the row of "Your own model server" in Settings → Model keys and choose **Models**. The "Models on your server" window shows:

- **On your server**: the models the server lists, each marked as added or with **Add**. If the server reports the size a model reads, Automatos fills it in. vLLM reports it. If the server does not report it, the list says "Size not reported" and you type it.
- **Add a model by name**: for a model the server does not list.
- **Added**: the models you added, each with edit and remove.

The fields:

| Field | Meaning |
|---|---|
| Model name | The name your server uses for the model, exactly. Automatos sends this name to the server and never changes it. A name cannot be changed after you add it: remove the model and add it again. |
| How much it reads (tokens) | The model's context size. Required. |
| Most it may write (tokens) | Optional. Left empty, it is a quarter of what the model reads, at most 4,096. |
| Can use tools | On by default. Turn it off for a model that cannot call tools. |
| Can read images | Off by default. |

Rules:

- A model that an agent uses cannot be removed. The answer names the agents. Give them another model first.
- A workspace can add a name once. Another workspace can use the same name for a model on its own server, and so can the install's list (`OWN_MODEL_MODELS`): each has its own entry with its own sizes.
- A model that was switched off for the workspace, as a lock on the install does, can be added again under the same name once the workspace's server is in use again. It takes the sizes you give then.
- A call uses the entry for the server that receives it. A workspace that saved its own server uses only the models it added there, never the install's entry of the same name.
- The **Models** window works on a server whose address you saved in Settings. When the address comes only from `OWN_MODEL_BASE_URL`, the window says "Add your model server in Settings → Model keys first." Use `OWN_MODEL_MODELS` for those models.
- A call for a model that was not added is refused before it is sent.

## How to find a model's size

The size is the number of tokens the model reads at once. It is set by how you start the server, not only by the model.

Automatos fills the size in when the server reports it in its model list, under the field `max_model_len` (vLLM does this). If your server does not report it, find it yourself.

The following comes from the public documentation of those servers, not from Automatos. Check it against your version.

- **vLLM:** the size is the maximum model length the server was started with. Look for the option in the vLLM documentation that sets the maximum model length (`--max-model-len`). If you did not set it, vLLM uses the model's own maximum, and the model list reports it.
- **Ollama:** the size is the context length the model runs with. `ollama show <model>` prints the model's context length. This can be larger than the context length Ollama runs it with. Look in the Ollama documentation for the setting that sets the context length (`num_ctx`), and enter the value the server really uses. Automatos cannot see it.

If you enter a size larger than the server really allows, the server will refuse long requests. Automatos then shows the "larger than" message in the table below.

## The smallest size supported

Automatos refuses a model that leaves too little room to read. The rule:

> the size it reads, less the most it may write, less a safety margin, must be at least the least room to read.

Two settings hold the numbers:

| Setting | Default | Meaning |
|---|---|---|
| `CONTEXT_FIT_MARGIN` | `0.05` | The share of the window kept free. Allowed from 0 to 0.25. |
| `OWN_MODEL_MIN_INPUT_TOKENS` | `24000` | The least room to read. Must be a positive number. |

A value outside its range is refused, and the message names the setting.

**Where 24,000 comes from.** It was measured on 1 December 2026, with a plain agent on a model that reads 32,767 tokens. The tool definitions took about 15,200 tokens. The parts of the prompt that are always kept took up to about 4,800. That is about 20,000 tokens before any conversation, and the setting adds a fifth on top. An agent with fewer tools needs less, so you can lower the setting for one. An agent with a long identity or many skills needs more.

**Worked example.** A model reads 32,767 tokens and you leave "Most it may write" empty.

- Most it may write: a quarter is 8,191, so the default is 4,096.
- Margin: 5% of 32,767 is 1,638 (rounded down).
- Room to read: 32,767 − 4,096 − 1,638 = 27,033.
- 27,033 is at least 24,000, so the model is accepted.

Now set "Most it may write" to 8,000. The room to read is 32,767 − 8,000 − 1,638 = 23,129. That is under 24,000, so it is refused:

> This model leaves 23,129 tokens to read after its answer and the margin, and a turn needs at least 24,000 (OWN_MODEL_MIN_INPUT_TOKENS). Give it a larger context window or a smaller most it may write.

With these defaults, a model that reads 32,767 tokens may write at most 7,129 tokens. With the default of 4,096 for the answer, the smallest window that is accepted is about 29,600 tokens. The most it may write must also be less than the size it reads.

## What a small model gets

This section is about models on your own server. Models from other providers are sized as they were before.

A model that reads 128,000 tokens or more gets the full prompt. On a model that reads fewer than 128,000 tokens, Automatos sets room aside before it builds the prompt:

- the most the answer may use for this call;
- the safety margin (`CONTEXT_FIT_MARGIN`);
- the tool definitions, which are sent beside the prompt;
- a small allowance for the joins between sections and the closing rules.

If the sections do not fit in what is left, Automatos leaves out sections of lower priority, lowest first, until they fit. It logs each one it leaves out.

Sections of the two highest priorities are never left out. These are the agent's identity, the product facts, the onboarding notes, the date and time, the owner's standing rules (these are capped in size), and, where the mode has them, the current task, the playbook, the mission and the planning history. If those alone are more than fits, the prompt stays over budget and a warning is logged. Other context, such as skills, memory, documents and tool lists, can be left out.

**Before a request is sent, Automatos checks that it fits.** On a model that reads fewer than 128,000 tokens, the request must fit in the size the model reads, less the most the answer may use, less the safety margin. If it does not:

1. Older turns of the conversation are summarised, as on any model.
2. If the request then fits only without the tool definitions, they are left out. A chat reply is still written, and it ends with a line that says it was written without its tools. An agent run (a board task, a mission step, a heartbeat or a channel reply) is stopped before it starts, and its ticket shows why: a run without its tools would only look finished.
3. If the request does not fit even without the tools, it is not sent, and the person sees why.

A model whose **Can use tools** is off is sent no tools. That is your choice, so it is not reported and it does not stop a run.

This check measures the first request of a turn. In a run with many tool steps, later requests grow with each step and are measured again only after the server refuses one.

## Tool calling

An agent uses tools by sending tool definitions with each request. The server must accept them.

- **vLLM:** according to the vLLM documentation, tool calling must be switched on when the server starts, with an option to enable automatic tool choice and an option that names a tool-call parser for the model. Automatos recognises the refusal by these two option names (`--enable-auto-tool-choice`, `--tool-call-parser`). Check the vLLM documentation for the exact options and the parser that fits your model.
- **Ollama:** according to the Ollama documentation, the model itself must support tools. Ollama answers that a model "does not support tools" when it does not.
- **llama.cpp's server:** Automatos also recognises its refusal "requires --jinja". Check its documentation.

If a server refuses the tools, Automatos does not retry without them. It shows the "refused the tools" message below. Either turn on tool calling on the server, or turn off **Can use tools** for that model in the **Models** window (or set `supports_functions` to `false` in `OWN_MODEL_MODELS`).

## When something goes wrong

`{host}` is the scheme, host and port of your server, for example `http://10.0.0.5:8000`. The path and the key are never shown. `{model}` is the model name.

| Message | What it means | What to check |
|---|---|---|
| Could not connect to the model server at {host}. | Nothing answered at that host and port. | The server is running. The address and port. Network and firewall between the API and the server. |
| The model server at {host} refused the key (HTTP 401). | The server answered 401 or 403 (the message shows which). | The key in Settings, or `OWN_MODEL_API_KEY`. The server's own key setting. |
| The model server at {host} did not answer with a model list. (the text may end "(HTTP 500)" or another status) | The server answered, but not with a model list. This is shown when you save the key or open **Models**. | The address, usually a missing or extra `/v1`. That the server is an OpenAI-protocol server. |
| The model server at {host} has no model called {model}. | The server does not have that model. It is not a lasting failure: the model stays in the catalogue. | The name matches the server's own name for the model. That the server has loaded it. |
| The model server at {host} did not answer in time. | The request timed out, or a gateway in front of the server did. | The server's load. The model is loaded. A first call to a large model can be slow. |
| The model server at {host} refused the tools in this request. Turn on tool calling there, or turn off "Can use tools" for {model}. | The server does not accept tool definitions. | See [Tool calling](#tool-calling). |
| The model server at {host} says this request is larger than {model} reads. Its size here is 32,767 tokens: check the server's. | The request is more than the server's real context size. The last sentence shows the size Automatos holds, when it can read it. | The size you entered against the size the server runs with. Lower the size in Automatos, or raise it on the server. |
| The model server at {host} answered "not found" for this address. Check the address in Settings → Model keys, including /v1 where the server needs it. | A 404 that names no model: nothing answers at this path. For the install's own server, the last sentence reads "Check OWN_MODEL_BASE_URL on the API service, including /v1 where the server needs it." | The address, mostly `/v1`. |
| The model server at {host} closed the connection before the reply was finished. | The connection was lost while the answer was streaming. | The server's log. Memory or restarts on the server. |
| This reply was written without its tools: their definitions take N tokens, and {model} reads M, too few for them and this conversation. | The tools did not fit beside the conversation, so the reply was written without them. It may be wrong where it needed a tool. | Start a new chat, give the agent fewer tools, or use a model that reads more. |
| This run was stopped before it started: its tools take N tokens, and {model} reads M, too few for them and the task. A run without its tools would only look finished. Give the agent a model that reads more. | An agent run could not be given its tools, so it was not started. | A model that reads more, or fewer tools for the agent. |
| {model} reads M tokens, and this request needs N with room for its answer, so it was not sent. Shorten the request or use a model that reads more. | The request does not fit even without tools. Nothing was sent to the server. | Shorten the request, or use a model that reads more. |
| Your own model server is not set up for {model}: add its address in Settings → Model keys, or set OWN_MODEL_BASE_URL on the API service. | The agent uses your server, but there is no address. | Add the server, or set `OWN_MODEL_BASE_URL`. |
| The model {model} has not been added to your own model server. Add it in Settings → Model keys → Models. | The model has no entry for your server. | Add it in the **Models** window. |
| The model {model} is not in this install's list of models on its own server (OWN_MODEL_MODELS). | The install's server has no such model in the list. | Add it to `OWN_MODEL_MODELS` and restart the API. |
| Add your model server in Settings → Model keys first. | The workspace has no saved address. | Save the server first. |
| Your model server's key could not be read. Save it again in Settings → Model keys. | The stored key could not be decrypted. | Save the key again. |
| {model} is used by {agents}. Give that agent another model first. | You tried to remove a model an agent uses. | Change the agent's model. |
| {model} is already added. | This workspace already has a model of that name. | Use the model that is already there, or change its sizes. |
| A model's name can't be changed. Remove it and add it again under the new name. | You tried to rename a model. | Remove it and add it again. |
| The address must start with http:// or https:// and name a host. | The address is not in the right form. | Add the scheme. |
| Put the key in the key field, not in the endpoint URL. | The address held a user name or key. | Move it to the key field. |
| The address can't have a ? or # part. Put the key in the key field. | The address had a query string or a fragment. | Remove that part. |
| Enter your model server's address, or a key for this install's model server. | You saved with no address and no key. | Give the address of your own server. If you use the install's server, give your key for it. |
| This install's key for its own model server is set with OWN_MODEL_API_KEY, not here. | You tried to save a platform key for this provider. | Set `OWN_MODEL_API_KEY` on the API service. |
| The context window and the most the model may write can each be at most 10,000,000 tokens. | A size is too large. | Check the number. |
| A model's name can't contain control characters such as line breaks or tabs. | The name has a line break or a tab in it. | Type the name again. |
| The address must start with https://. | On the `enterprise` and hosted editions an address saved in Settings must be `https`. | Use the server's `https` address. For a server inside your network on `enterprise`, use `OWN_MODEL_BASE_URL` on the API service. |
| The address can't be used: this install calls only a public https:// address it can look up. | On the `enterprise` and hosted editions the name could not be looked up, or it points somewhere the API may not call, such as inside a private network. The API's log holds the reason. | Use a public address. For a server inside your network on `enterprise`, use `OWN_MODEL_BASE_URL` on the API service. |
| This install did not call the model server at {host}: it calls only public https:// addresses it can look up. Change the address in Settings → Model keys. | On the `enterprise` and hosted editions a call, a **Test** or the **Models** window was stopped before connecting: the saved address is not `https`, its name could not be looked up, or it now points somewhere the API may not call. | The address in Settings, and where its name points. |
| Enter the address for this key, e.g. https://models.example.com/v1 | You saved with no address on the `enterprise` or hosted edition. | Type the server's address. |
| The answer from the model server at {host} took longer than this install allows. | On the `enterprise` and hosted editions, one call to a workspace's server ran past `OWN_MODEL_WORKSPACE_CALL_MAX_SECONDS`. | The server's speed and load. A smaller "Most it may write" for the model. The operator can raise the limit. |
| The answer from the model server at {host} was larger than this install allows. | The answer passed `OWN_MODEL_WORKSPACE_CALL_MAX_BYTES`, or it arrived compressed and was not read. | A proxy in front of the server that compresses answers. The operator can raise the limit. |
| Too many requests from this workspace to the model server at {host} are already in progress. Try again in a moment. | The workspace already has `OWN_MODEL_WORKSPACE_CALLS_IN_FLIGHT` calls to its server in progress on this API process. | Wait for one to finish. The operator can raise the limit. |
| The context window must be a positive number of tokens. / The most the model may write must be a positive number of tokens. | A size is empty, zero or not a whole number. | Enter whole numbers. |
| The most the model may write (N tokens) must be less than its context window (M tokens), so it has room to read. | The answer limit is not under the window. | Lower it. |
| This model leaves N tokens to read after its answer and the margin, and a turn needs at least 24,000 (OWN_MODEL_MIN_INPUT_TOKENS). Give it a larger context window or a smaller most it may write. | The model is too small. See [The smallest size supported](#the-smallest-size-supported). | The two sizes. |

Automatos recognises the server's wording for "tools refused", "request too large" and "no such model" from phrases that vLLM, Ollama, llama.cpp, Hugging Face TGI and LM Studio use. A server that words these in another way gets the general handling. A call meant for your server is never sent to another provider when it fails.

## Embeddings on your own server

Automatos embeds text (document chunks, memories, search queries) to store and find it by meaning. It can do that on your own server, when the server answers the OpenAI embeddings protocol. This is set for the whole install, on the API service. An address that a workspace saved in Settings → Model keys is never used for embeddings.

| Setting | What it holds |
|---|---|
| `EMBEDDING_PROVIDER` | `own_server`. It wins over the stored `embeddings` provider. You can also choose `own_server` as the provider in Settings → System Settings → Embeddings. |
| `EMBEDDING_MODEL` | The server's own name for the embedding model. With `EMBEDDING_PROVIDER=own_server`, this is the model used. |
| `OWN_MODEL_EMBEDDING_BASE_URL` | The address of the embedding server, with `/v1` where the server needs it. Empty: the chat address, `OWN_MODEL_BASE_URL`. |
| `OWN_MODEL_EMBEDDING_API_KEY` | The key for the embedding server, when it is not the chat address. Optional. |
| `OWN_MODEL_EMBEDDING_DIMENSION` | The size of the vectors the model gives. Required. |

With no address in either setting, embeddings are not built. The memory and knowledge search report that they are off, and the reason names both settings.

**Each address has its own key.** When embeddings go to the chat address, they carry `OWN_MODEL_API_KEY`. When they go to a different address, they carry `OWN_MODEL_EMBEDDING_API_KEY`, or the placeholder when that is empty. `OWN_MODEL_API_KEY` is never sent to a different address. Two addresses are the same only when they are the same text, after spaces at the ends are removed.

**The size must be declared.** Automatos does not guess it from the model's name. Find it in the model's documentation. Every vector store in use must take the same size:

- `S3_VECTORS_DIMENSION`, when `S3_VECTORS_ENABLED` is on;
- `FIELD_EMBEDDING_DIM`, when the memory store answers at start.

When `EMBEDDING_PROVIDER=own_server` is set in the environment, the API refuses to start when `OWN_MODEL_EMBEDDING_DIMENSION` is not set. When `own_server` was chosen in Settings, a missing size does not stop the start: an error is logged, and embeddings are refused until the size is set. Settings refuses that choice in the first place while no size or no address is set. On both paths the API refuses to start when a store in use expects another size. Each message names the settings and both numbers. No call is made to your server at start-up. When the server later returns a vector of another length than the declared size, that call fails, and nothing of that length is written.

The code index takes its column size from the declared size. The document store of the `local` edition (`document_chunks` in Postgres) has no size setting, and the start-up check does not read it.

**Changing the embedder means embedding everything again.** Vectors from one model cannot be compared with vectors from another, even when the sizes match. Switching to your own server, or to another model on it, on an install that already has documents or memories means building those again. That is not automated. [Changing the model on a running install](bedrock-embeddings.md#changing-the-model-on-a-running-install) describes what that involves.

Embeddings on your own server cost 0. Their token counts are still recorded.

The in-process embedder `huggingface_local` needs the `sentence-transformers` library, which the published image does not include. Where the library is missing, Settings does not offer it, and choosing it by a setting gives a message that says so. To run an embedder you host, use `own_server`.

On a chart install, see [On a Helm chart](#on-a-helm-chart).

## Lock an enterprise install to your own server

An `enterprise` install can be locked to its own model server. Under the lock, the model calls listed below go to that server or are refused, and no workspace can add a key for any provider.

Set these on the API service (the Helm chart does it for you, see the next section):

| Setting | What it holds |
|---|---|
| `ENTERPRISE_LLM_PROVIDER` | `own_server` |
| `OWN_MODEL_BASE_URL` | The server's address. |
| `OWN_MODEL_MODELS` | The models on the server, as above. |
| `ENTERPRISE_ALLOWED_MODELS` | The model names agents may use, separated by commas. Each must be in `OWN_MODEL_MODELS`, written exactly the same. |
| `ENTERPRISE_DEFAULT_MODEL` | The model Auto and new agents start on. Required when more than one model is allowed. |
| `ENTERPRISE_SYSTEM_MODEL` | Optional: the model for background work. It must be an allowed model. |
| `ENTERPRISE_EMBEDDING_MODEL` | The embedding model on your server. Required: a lock that leaves embeddings on another provider is not a lock. |
| `OWN_MODEL_EMBEDDING_DIMENSION` | The size of that model's vectors. It must agree with the stores in use. |
| `OWN_MODEL_API_KEY`, `OWN_MODEL_EMBEDDING_BASE_URL`, `OWN_MODEL_EMBEDDING_API_KEY` | Optional, as described above. |

The API refuses to start when one of these is missing or does not fit the others, and the message names the setting.

What the lock does:

- An agent, Auto, memory distilling, the decision engine and spoken turns run on the allowed models on your server. A model that is not allowed is refused when it is saved and when it is called.
- Saving a model key is refused for every provider, and the **Models** window is closed: the install's list is the only list.
- Blog cover images are refused, because a chat server does not make images. Rerank is off.
- "Where model calls go" in Settings shows each part on your own server, or refused.

The lock covers the calls the API makes to a chat model or an embedding model. Services with a provider key of their own, such as the workspace worker and voice, are set up apart from it: on a locked install, leave their keys out of the Secret.

One provider can be locked at a time: Amazon Bedrock or your own server.

## On a Helm chart

The chart reads both keys from the Secret that `existingSecret` names, as optional keys, in every edition, locked or not: `OWN_MODEL_API_KEY` for the server, and `OWN_MODEL_EMBEDDING_API_KEY` for an embedding server at another address. Leave out a key your server does not need. The chart refuses either key in `config`, where it would be plain text in the pod spec.

**An install that is not locked** sets the server through the chart's free-form `config` map: `OWN_MODEL_BASE_URL`, `OWN_MODEL_MODELS` as one JSON list on one line, and, for embeddings, the settings in [Embeddings on your own server](#embeddings-on-your-own-server).

**An `enterprise` install locked to your own server** names it under `edition.enterprise.models` instead:

```yaml
edition:
  authEdition: enterprise
  enterprise:
    models:
      provider: own_server
      default: gemma-4-26b-it        # required with more than one model
      ownServer:
        address: http://model-server.models.svc:8000/v1
        models:
          - id: gemma-4-26b-it
            contextWindow: 32767
            maxOutputTokens: 4096   # optional
            tools: true             # optional
            vision: false           # optional
          - id: gpt-oss-20b
            contextWindow: 131072
        embedding:
          address: ""               # empty: the chat address
          model: nomic-embed-text
          dimension: 768
```

The chart turns this into `OWN_MODEL_BASE_URL`, `OWN_MODEL_MODELS`, `OWN_MODEL_EMBEDDING_BASE_URL` (when the embedding address is set), `OWN_MODEL_EMBEDDING_DIMENSION`, `EMBEDDING_PROVIDER=own_server` and `EMBEDDING_MODEL`, the lock's `ENTERPRISE_*` settings with the models' ids as the allowed models, and the declared size into `VECTOR_STORE_DIMENSIONS`, `S3_VECTORS_DIMENSION` and `FIELD_EMBEDDING_DIM`. Write the numbers and `true` or `false` without quotes. Rendering stops, with a message that names the value, on a missing address, model list, model id, `contextWindow`, embedding model or size, on a `default` or `system` that is not one of the ids, and on any of these settings also set in `config`. The chart's README lists every refusal.

The chart adds no network rule of its own. If your cluster limits where the API's pods may connect, allow the model server's address and port, and the embedding server's.

## What Automatos records

Every call to your server is recorded with its token counts, input and output. The cost is 0. It is booked at 0 in the usage record, and your own server's calls use no credits.

## Calls that still go elsewhere

An agent's own model runs on your server. A call meant for your server is never sent to another provider. If the server cannot be used, the call fails with a message from the table above.

These other parts of the platform choose their provider on their own, and adding a model server does not move them. Each one is shown with what it uses by default and what controls it. Each can be set to your own server, except the two that say otherwise.

Settings → Model keys shows the same list for your install, with the provider each part uses now: the card "Where model calls go" at the bottom of that tab. It shows the install's own settings, so on the `local` edition everyone sees it, and on other editions only a system admin does.

| Part | What it uses today | What controls it |
|---|---|---|
| Orchestrator tier (Auto) and the heartbeat | The provider and model in the system settings category `orchestrator_llm`. | The `orchestrator_llm` system settings. |
| System tier (chat helpers, planner, verifier, document processing, RAG, memory integration, the language-to-SQL helper and other internal calls) | The provider and model in the system settings category `system_llm`. | The `system_llm` system settings. |
| The decision engine | Off by default. When any of its modes is on, its provider setting is `openrouter` unless you change it. The other values it accepts are `typesafe`, `llm` (the System tier), `bedrock` and `own_server`. On `own_server` it needs its model set, and the model must be in your server's list. | System settings category `decision_engine`: `provider`, `model` and the mode settings. |
| Memory distilling | With no provider set, it works the provider out from its model's name, as before. A name alone never selects your own server: set the provider to `own_server` for that. | Provider: `memory.distill_provider`, else `MEMORY_DISTILL_PROVIDER`. Model: `memory.distill_model`, else `MEMORY_DISTILL_MODEL`, else the System tier's model. |
| The spoken model (spoken turns of a chat) | `claude-haiku-5-5` on `anthropic`. If a key for that provider is open to the workspace, a spoken turn answers on it instead of on the agent's model. With no such key, or when policy refuses it, the turn stays on the agent's model. Set to `own_server`, a spoken turn answers on your server when the model is in its list, and stays on the agent's model when it is not. | `SPOKEN_MODE_MODEL` and `SPOKEN_MODE_PROVIDER`. Setting either to empty turns the spoken model off. |
| The blog cover image | OpenRouter unless you change it. It cannot run on your own server: it makes an image, and a chat server does not. | Provider: `content_creation.blog_cover_provider`, else `BLOG_COVER_PROVIDER`. Model: `content_creation.blog_cover_model`, else `BLOG_COVER_MODEL`. |
| Embeddings (document chunks, memories, search queries) | The provider in the `embeddings` system settings. A new install seeds it with `openrouter`. `own_server` runs them on your own server: see [Embeddings on your own server](#embeddings-on-your-own-server). | `embeddings.provider`, or `EMBEDDING_PROVIDER`. `EMBEDDING_PROVIDER=own_server` wins over the stored setting. |
| Rerank of search results | Cohere, over HTTPS to `COHERE_RERANK_URL`. It cannot run on your own server. With no `COHERE_API_KEY` the results keep their order and nothing is sent. | `rag.rerank_enabled` (on by default), `rag.rerank_model`, `COHERE_API_KEY`. |

If your install must not send text to any other provider, set each of these to a provider you accept, or switch the part off, before you rely on it.

## Not yet

This page does not cover this, because it is not built:

- An address inside a private network, saved by a workspace on the `enterprise` edition. Until an operator can name the private addresses a workspace may use, such a server is set for the whole install with `OWN_MODEL_BASE_URL`.
