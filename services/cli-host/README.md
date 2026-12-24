# Automatos CLI host (PRD-234 Session Mode)

The local process that runs `runtime: cli` tickets as **your own CLI sessions on
your machine** — Claude Code, Codex, GitHub Copilot and Antigravity today, the others as their adapters land — with
Automatos (the local edition, in Docker) as the manager above them.
Standard-library Python 3.9+, nothing to install.

**Which CLI is a parameter of the ticket.** The pattern is
`docs/architecture/CLI-RUNTIME-ADAPTER-DESIGN.md`; in this package it is two
files and a folder:

| Where | What |
|---|---|
| `presets.py` | one `CliPreset` row per CLI — how it is *spelled*: binary, flags, hook events and timeout literal, the env it must never inherit, the arguments that break the subscription or our gate, how to tell "logged in with the operator's own plan" |
| `adapters/base.py` | the seven-method contract every CLI runs through; `PresetAdapter` implements all of it from the preset |
| `adapters/<cli>.py` | only what a preset cannot say — where a config home lives, a translating hook shim, a different transcript |

Served today: **Claude Code** (native tier) and **Codex** (hooks tier — a per-agent
`CODEX_HOME` under the host's state dir with your `~/.codex/auth.json` linked in,
hooks as `config.toml` tables, `codex resume <id>` for continuity; `codex login`
with your ChatGPT plan is required — an API-key login is refused before spawn)
and **GitHub Copilot** (hooks tier — `copilot -p` per turn in a per-agent
`COPILOT_HOME`, Claude-format hooks; `copilot login` with your Copilot seat, see
[GitHub Copilot CLI](#github-copilot-cli-prd-253) below) and **Antigravity**
(hooks tier — `agy -p` per turn with an ephemeral per-session plugin bundle under
`<state_dir>/sessions/.host-config/<task_id>/`, macOS only for now, see
[Antigravity CLI](#antigravity-cli-prd-283) below).

The host announces every CLI in the registry with `served: true/false` and why;
the backend claims a ticket for a host only when that host serves the ticket's
CLI. A CLI the registry knows but this host cannot run is an honest line on the
ticket, never a silent fallback to another CLI.

```
make cli-host PAIR=XXXX-XXXX   # first time — the code comes from Settings → Session mode
make cli-host                  # afterwards; Ctrl-C to stop
make cli-host-install          # or: run it as a login service — always on (below)
```

## Always on: the host as a login service

One host per machine serves every `runtime: cli` agent of the workspace, so
"my agents are always available" means "this process is always running". A
terminal window is not that. `make cli-host-install` registers the host with
your login session manager — a launchd LaunchAgent on macOS, a `systemd --user`
unit on Linux, a Task Scheduler login task on Windows (`--install`; the task runs
the host under a small supervisor, `winservice.py`, because Task Scheduler only
restarts a task that fails to start) — with the same directories `make cli-host`
would use:

- starts at login, restarts within 15 s whenever it exits non-zero (a crash,
  the backend not being up yet, or a deliberate drift restart);
- logs to `~/.automatos/cli-host/host.log`;
- `make cli-host-status` / `make cli-host-restart` / `make cli-host-uninstall`.

A clean exit stays down on purpose: that is the host telling you it needs you
(not paired yet, no directory allowed). Pair first with `make cli-host PAIR=…`.

**It keeps itself current.** Every ticket spawns a fresh `claude`, so a Claude
Code update is used by the next session with no restart. The host's own code
is different: it is loaded at start. So the host drains and exits for a restart
when (a) its own files changed on disk (you switched branches or pulled), or
(b) the backend answers a heartbeat with a different host contract (the app was
rebuilt). `make up` also sends it a nudge (`SIGHUP`) after every rebuild.
"Drain" means: no new claims, running sessions finish, then exit `75` — the
service manager restarts it on the new code. In a terminal, `make cli-host`
simply exits; start it again.

## Native Windows (#818)

The host runs on Windows 10 1809 and later as well as macOS and Linux, standard
library only. The guide's §1a (*Session mode on native Windows*) is the operator's
view; underneath:

| Unix | Windows | Where |
|---|---|---|
| a pty; stop = SIGHUP/SIGTERM/SIGKILL to the process group | ConPTY through ctypes; each session in a kill-on-close job object; stop = close the console, then end the job | `ptyproc.py`, `conpty.py`, `winjob.py` |
| hooks over `hooks.sock`, peer-PID checked | a named pipe, random per start; an HMAC handshake on each connection's own thread with a key handed to the session; the shim checks the server PID and denies rather than wait | `hook_pipe.py`, `hook_shim.py` |
| `--nudge` = SIGHUP | a restart-request file the host watches; `--uninstall` leaves a stop request | `lifecycle.py` |
| launchd / systemd | a Task Scheduler login task running a supervisor | `winservice.py` |
| `flock` | `msvcrt.locking` | `filelock.py` |
| the login shell | PowerShell (`pwsh`, then `powershell`, then `cmd.exe`) | `terminal_server.py` |

Refused on Windows, each with a sentence: an older Windows (`__main__.py`), a
`.cmd` or `.bat` launcher (`ptyproc.windows_command_line`), a sandboxed session
(`sandbox.WINDOWS_HINT`) and Codex (`codex_windows`).

## What it does, in one turn

1. Claims a ticket the board holds for a `cli` agent (same exactly-once claim the
   dispatcher uses; the ticket arrives with a pre-assigned session id).
2. Resolves the ticket's working directory against **this host's own allowlist**
   (`--allow DIR`; `make cli-host` registers `./workspaces`). Anything outside is
   refused before a process starts.
3. Writes the session's files under `~/.automatos/cli-host/sessions/<ticket>/`
   (the ticket — which names its deliverables folder — and a stable system prompt
   that says what the session can reach and how to ask) — never into your
   repository. The launch config (a hooks-only `settings.json` and, when the ticket
   offers Automatos tools, `mcp.json` with its per-ticket token) goes in a host-only
   folder beside it, `~/.automatos/cli-host/sessions/.host-config/<ticket>/`, which
   the session's own tools and shell cannot reach. It records the folder-trust
   decision where Claude Code reads it (`~/.claude.json`, one flag, backup kept), for the
   working folder and for that session folder, which the launch adds with
   `--add-dir` and Claude Code would otherwise stop to ask about.
4. Spawns **your** CLI under a pseudo-terminal it only drains — interactively
   for Claude Code and Codex, `copilot -p` for GitHub Copilot (below) — with the
   argv its preset spells — for Claude Code: `--session-id`,
   `--permission-mode acceptEdits`, `--append-system-prompt-file`, `--settings`,
   `--setting-sources user`, `--strict-mcp-config`, `--add-dir`, `--name`,
   `--model` when the agent has one, `--worktree` for git repositories, and a
   short pointer prompt. Never `-p`, never `--bare` for Claude Code (each preset's
   forbidden list is asserted on every command line).
5. Hooks carry the turn over one bus, whatever the CLI: `PreToolUse` is the
   policy gate — it reads what the call *does* (read, write, run a shell) so the
   rules are the same for every CLI: file tools inside the directory, the Bash
   gate below, never `git push` (outside dev-box mode); `PostToolUse` the files touched; `Stop` the end
   of the turn with the final text; for Claude Code, `StopFailure` a turn that
   ended on an API error (a dropped connection, say), which ends the session at
   once and fails the ticket with the error's own words instead of leaving it
   idle at its prompt until the session timeout. A permission prompt that would
   reach the TUI is denied — nobody is watching it. (GitHub Copilot can ask
   again for a call the gate already allowed, for a path or URL check of its
   own: that request gets the gate's verdict on the same call, at once.)
6. On `Stop` (for a CLI whose turn is the process, its exit) it reads the
   transcript for token usage, terminates the process,
   copies what the session wrote in its own ticket folder into the deliverables
   folder (below) and posts the result. Only a held command forces `review`
   (below).
7. A usage limit is a pause, not a failure. When Claude Code shows its limit (its
   usage limit menu, its note that it will carry on by itself at the reset, or a
   `rate_limit` API error) the host ends the session as soon as it appears, puts
   the ticket back in the queue and claims no Claude Code ticket until the reset
   the screen states, a weekly limit's date included ("resets Nov 20, 9am
   (Europe/Berlin)"). With no reset time it can read, it checks again after 15
   minutes, and that re-check never cuts a later stated reset short; a newly
   stated reset always replaces the one held. A session that times out or exits
   early is a pause only when its terminal shows the CLI's own limit notice:
   work that merely mentions a rate limit fails like any other.

## The Bash gate (PRD-245)

A shell command is read the way a shell reads it, then judged by every simple
command in it:

- **Segments.** The line is tokenised quote-aware (`shlex`, POSIX rules) and cut
  only on unquoted `&&`, `||`, `;`, `|`, `&`, parentheses and newlines — a `|`
  in a grep pattern or a `;` in a commit message is a character. An unbalanced
  quote is held for you, never allowed on a guess.
- **Verbs.** Each segment is judged by its verb once shell keywords (`for … in`,
  `do`, `done`, `if`, `then`, `while`, …) and leading `NAME=value` assignments
  are peeled off. Assignments and loop variables are remembered for the rest of
  the line, so `D=…/deliverables; ls "$D/tasks"` is judged on the real path;
  `$(…)` and backtick substitutions are judged as command lines of their own;
  `git -C <path> <sub…>` is judged as `git <sub…>` with `<path>` inside the
  roots. The default allowlist is read-only git (`status`, `diff`, `log`,
  `ls-files`, `blame`, `rev-parse`, …), the text verbs (`ls`, `cat`, `grep`,
  `rg`, `find`, `sort`, `uniq`, `cut`, `tr`, `sed`, `awk`, `date`, `jq`, `diff`,
  `stat`, …) and the build/test verbs (`pytest`, `npm test`, `make test`, `tsc`,
  …); an interpreter may run a file inside the roots (never `-c`/`-e`); the
  agent's `allowed_tools` add to the list. `xargs`, `env`, `sh`, `bash`, `eval`
  and `sudo` are never on it. `git push`, `git remote add`, `gh pr create`,
  `sudo`, `rm -rf /` and `curl … | sh` are denied on sight, in every spelling
  the gate can read (`git -C x push`, a newline, `$(git push)`, a subshell).
  In [dev-box mode](#dev-box-mode-the-session-publishes-its-own-work) git and gh
  follow that section's table instead.
- **`gh` reads, and only reads** (outside dev-box mode). Sessions never publish, so every `gh`
  subcommand not known to be a read is refused — an issue, a pull request, a
  release, a workflow run, an SSH key, an extension, an alias — and so is `gh api`
  with a body or any method but `GET`/`HEAD` (PRD-253 S0.3).
- **What the gate cannot read is a card, even in Auto.** A shell's `-c` or an
  `eval` is judged as the command line it runs (`bash -c 'git push'` is denied).
  A command whose name is decided only when it runs (`$CMD`, `git${IFS}push`),
  code an interpreter takes inline (`python3 -c`, `node -e`) and a shell reading
  its commands from input (`echo … | sh`, `bash -s`, `source /dev/stdin`) are held
  for you — in Auto mode too, where an unlisted verb otherwise runs. A write tool
  that names no file is refused in every mode.
- **Plan is read-only, on every CLI.** In Plan mode only the read-only part of
  the allowlist runs (`PLAN_BASH_ALLOW`: no git write, test runner or `npm run`),
  and a redirection into a file or an in-place edit (`sed -i`) is a card. A CLI
  with no plan mode of its own has nothing else holding it read-only. Its ticket
  file says to end the turn with the plan, which reaches the backend as a
  `PlanReady` event in the final flush. The result always waits for that flush
  (PRD-253 Wave P).
- **Every global option is peeled first.** `git -c k=v push`,
  `git --git-dir=… push` and a repeated `-C` all reach the never-allowed list as
  `git push`; `gh -R owner/name pr create` likewise. A path a global names is
  confined like any argument.
- **A program is read, not just its verb.** `awk` and `sed` stay on the list
  because a ticket needs them, but their program is refused when it can run a
  command of its own (`awk 'BEGIN{system(…)}'`, a pipe to a command, `print >
  file`, gawk's `@include`, sed's `e` command or `s///e` flag) or when the gate
  cannot see it at all (`-f progfile`, gawk's `-E`). Options are read as getopt
  reads them (`sed -e's/a/b/e'`, `sed -n p f -e …`). An awk program is read as
  written: a `|` anywhere in it, a regex or a string too, is refused
  (`awk '!/tests\/|alembic/'`). A sed script is read as sed reads it
  (`sed_script.py`): `e`, `r`/`R`, `w`/`W` and the `e`/`w` flags of `s` are
  refused where sed reads a command or a flag, so `sed -n '/warning/p'` runs and
  `sed '/x/r ../y'` is refused. A script the gate cannot follow (an unterminated
  regex, an unknown command, a control character, a shell variable in it) is
  refused.
- **A pattern or a program is data** (`shell_data.py`). A grep, rg or `git grep`
  pattern, a `git log --grep`/`-S`/`-G` value, a sed program and a jq filter
  are text the tool reads, so the command-word rules (a migration tool,
  `docker`, `psql`, …), the `..` check and the path check leave them out:
  `jq '.. | objects'` and `grep -v /tests/` are not a traversal or a read of
  `/tests`. An awk program is left out of the path check only. Only when the reading is
  certain: an option the gate does not know, or a pattern option after the
  first operand, leaves every word judged. Quoting a path hides nothing
  (`cat "../x"` is refused), text a shell runs (`bash -c`, `eval`, `$(…)`)
  is still a command, a wrapper hides no rule (`time alembic upgrade head` is
  asked), and the never-allowed list still reads the raw line. A pattern or
  program held in a variable (`jq "$F"`) is not data. `ssh` is not read: only
  its argument's words meet the ask-list (`ssh h 'alembic upgrade head'` runs).
- **What `find` would run is judged too.** `-exec`/`-execdir`/`-ok`/`-okdir`
  hand their command to the same rules (`-exec cat {} \;` runs, `-exec rm {} +`
  and `-exec sh -c …` are held), and `-delete`/`-fprint…` are held for you.
- **Process substitution is a command, not a redirection.** `<(cmd)` and
  `>(cmd)` run `cmd` whether or not the outer command reads the result, so the
  parenthesis is always its own token and `cmd` is judged (`echo <(git push)` is
  denied).
- **A here-document's body is data — unless its delimiter says otherwise.**
  `<<'EOF'` bodies are inert and never judged, so a file may contain the text
  `$(git push)`. An unquoted `<<EOF` expands as the shell reads it, so the
  substitutions inside that body are judged as command lines of their own.
- **Verbs that only print a path** (`echo`, `printf`, `basename`, `dirname`,
  `date`, `true`) may name one — `echo "see /etc/hosts"` is a string. The
  exemption stops at the top level: inside `$(…)` the output becomes another
  command's argument, so `cat $(echo /etc/hosts)` is denied, and a redirection
  target is always confined.
- **Read confinement.** Every absolute or `~` path an allowed verb names — also
  as an option value (`--file=/etc/x`) — must resolve inside the session's roots
  (the working folder, its worktree, the ticket folder). Outside is **denied**,
  never held: `cat ~/.automatos/cli-host/host.json` is refused. A glob is judged
  by the directory of its literal prefix; a path built from a reference the line
  never defined (`$HOME/x`, `${HOME:-/etc}/x`, `$1/x`) is held. `cd` follows the
  same rule. Relative paths resolve under the working folder, and `..` is
  refused wherever it appears in one (`./../x`, `a/../../x`) — a git range
  (`main..HEAD`) is not a traversal.
- **Redirections.** The targets of `>`, `>>`, `<`, `2>`, `&>` follow the same
  rule; `/dev/null`, `/dev/stdout` and `/dev/stderr` are always fine.
- **Everything else** — a verb outside the allowlist — is **held** (in Auto
  mode it runs, with its paths still judged; see *Permission modes* in
  `docs/getting-started/self-hosting.md`): the session
  waits while the command is shown as a card on the ticket's Canvas, in the
  Questions tab, the bell and on Telegram. No answer in time is a deny. The wait
  is `--ask-timeout` (an hour by default), but never more than 530 s inside a
  turn: a CLI's hook waits at most 560 s for the host, and the host answers
  first (PRD-253 D4).

A guardrail against accidents on your own machine, not a sandbox: what a
command reads through data it fetched at run time (`$(cat list)`, a `for` over
the output of a command) is beyond a static gate, and so is what an allowed
command RUNS — `python x.py`, `npm run x`, `pytest` (a `conftest.py`) and
`git commit` (a hook) execute code the session wrote.

## The session sandbox (`sandbox.py`)

That is the operating system's job. Every Claude session's `--settings` file
also switches on Claude Code's own Bash sandbox (bubblewrap on Linux and WSL2,
Seatbelt on macOS), which confines every shell command and every process it
starts. Credential stores (`~/.aws`, `~/.ssh`, `~/.config/gh`,
`~/.git-credentials`, …), the Claude login, the host's state dir and the
platform checkout's `.env` family are unreadable; writes stay in the session's
folders (`.git/hooks` and `.git/config` stay read-only); the network is the
package registries plus `--session-allow-domain HOST` (and GitHub, for a
[dev-box](#dev-box-mode-the-session-publishes-its-own-work) session), and any other host is
refused, never asked. `failIfUnavailable` and `allowUnsandboxedCommands: false`
leave no unsandboxed path, and `autoAllowBashIfSandboxed: false` keeps the gate
deciding every call first. On Linux the host checks for `bwrap` and `socat` and,
without them, does not serve Claude (`claude_sandbox_unavailable`, with the
install command). On native Windows there is no sandbox to configure, so a
sandboxed session is refused with the same reason and the way out.
`--no-session-sandbox` turns it off for a host that is already isolated (a VM, a
container, a dedicated user with no credentials).
Codex sandboxes itself (`-s workspace-write`). GitHub Copilot sessions get
Copilot's own sandbox, configured the same way ([below](#github-copilot-cli-prd-253)).

## Dev-box mode: the session publishes its own work

For a machine that is your development machine, where Auto helps build the code it
runs on. With `--dev-box`, a Claude Code session commits, pushes its own ticket
branch and opens a pull request itself, then reports it on its ticket. You review
and merge. Off by default: without the flag nothing in this section applies.

**GitHub is the wall.** Sessions push with a fine-grained token of your own GitHub
account, so what stops a push to the default branch or a merge without review is the
repository's ruleset, with its admin bypass set to "pull requests only": GitHub then
refuses a direct push to the default branch even from an admin. The command gate is a
second layer that refuses those on its own, and much else (below).

**Only under the sandbox.** With `--no-session-sandbox` the mode never applies: no
token, no GitHub network, the gate and the brief as without it. The host says so once
at start, and announces `dev_box: false`.

### Turning it on

1. Set up the token and the ruleset ([below](#setting-up-github-once)).
2. Put the token in the host's state directory, alone on one line, readable by you only.
   Paste it at the prompt (then Enter, Ctrl-D) so it stays out of your shell history:
   ```
   ( umask 077 && cat > ~/.automatos/cli-host/agent-github-token )
   chmod 600 ~/.automatos/cli-host/agent-github-token
   ```
3. Set your git identity if you have not: `git config --global user.name …` and
   `git config --global user.email …`. The host reads it once at start and hands it to
   each session (`GIT_AUTHOR_*`, `GIT_COMMITTER_*`): the sandbox cannot read
   `~/.gitconfig`, and git refuses to commit without one. Unset: a warning, and none.
4. Start the host with the flag: `make cli-host CLI_HOST_ARGS=--dev-box`, or
   `make cli-host-install CLI_HOST_ARGS=--dev-box` for the login service (the
   installed service keeps the flag). The host log says at start whether the token
   loaded, and the host announces `dev_box: true` in its capabilities.

The file is read for every session, so a new token is used by the next ticket with
no restart. If it is missing, open to other users (any group or other permission
bit), a link, owned by another user or not a single token, the host logs a warning
and the session runs exactly as it would without the mode. On Windows the host
cannot check the file's permissions and loads no token.

Only Claude Code sessions get it. GitHub Copilot would take `GH_TOKEN` as its own
login, and Codex's sandbox has no per-host network list; both run as before on a
dev-box host. The Canvas terminal is your own shell and never carries the token.

### What a dev-box session gets

| Piece | In dev-box mode | Where |
|---|---|---|
| Environment | `GH_TOKEN` = the token, the only variable that holds it. Git is configured through `GIT_CONFIG_COUNT` / `GIT_CONFIG_KEY_n` / `GIT_CONFIG_VALUE_n`, never a file in the session folder or the repository: `credential.https://github.com.helper` is reset, then set to a helper that answers `x-access-token` and `$GH_TOKEN` (read when git runs; the value is in no config entry); `push.default=simple`; `url.https://github.com/.insteadOf` for `git@github.com:` and `ssh://git@github.com/`, so an SSH remote pushes over https with the token. `GH_CONFIG_DIR` is a folder of the session's own, which does not exist (gh starts on its defaults; the sandbox keeps `~/.config/gh` unreadable) and is removed when the session ends. `GIT_AUTHOR_NAME`, `GIT_AUTHOR_EMAIL`, `GIT_COMMITTER_NAME`, `GIT_COMMITTER_EMAIL` = your global git identity. An inherited `GH_TOKEN`, `GITHUB_TOKEN`, `GH_ENTERPRISE_TOKEN`, `GITHUB_ENTERPRISE_TOKEN`, `GH_CONFIG_DIR`, `GIT_CONFIG_PARAMETERS`, git identity and every inherited `GIT_CONFIG_*` are dropped. | `env.github_env` |
| Sandbox network | adds `github.com` (git), `api.github.com` (gh), `codeload.github.com` and `raw.githubusercontent.com` (archives and raw files package installs fetch). Not `uploads.github.com` or `objects.githubusercontent.com`: release uploads and downloads, which no allowed command makes. Every other restriction stays: the credential stores, the Claude login, the platform's secrets and the host's state directory (the token file is in it) stay unreadable. | `sandbox.GITHUB_DOMAINS` |
| Command gate | the table below. What it allows joins the session's Bash allowlist, so it runs without a card in every mode but Plan, where a push is a card like any write. | `dev_box_policy.py`, `dev_box_git.py`, `dev_box_config.py`, `dev_box_gh.py` |
| File tools | Write and Edit inside any `.git` folder (its config, its hooks, a worktree's `.git` file), as written or through a link: refused. A path the host cannot resolve is logged and refused. | `dev_box_policy.write_refusals` |
| System prompt | "never push" is replaced by a short section: work on your own ticket branch, `git commit -s` with `type(scope): description`, `git push -u origin <branch>`, a ready pull request with `gh pr create --base <default> --head <branch>` and a body that says what changed, why, how it was verified and what was not, never merge or push the default branch or force-push a shared one, then `update_ticket` with `pull_request_url`, `branch`, `commits`, `tested` and a `note`, never a status: the ticket goes to you for review. The same text for every ticket on the host, so the prompt cache holds. | `session_prompt.DEV_BOX_SECTION` |

The repository's own default branch is read from the checkout when the session
starts (`git symbolic-ref refs/remotes/origin/HEAD`, no network) and protected beside
the named list; origin's owner (`git config remote.origin.url`) is the only owner a
new remote, a `gh -R` write or a `gh api repos/<owner>/…` write may name.

### The command gate in dev-box mode

| Command | Dev-box mode | Why |
|---|---|---|
| `git push -u origin <branch>`, `--set-upstream`, `-f`, `--force`, `--force-with-lease`, `+<branch>`, `HEAD:<branch>`, `git push origin --delete <branch>`, `:<branch>` | allowed when every destination is an unprotected branch | publishing the ticket's branch is the work |
| a push to `main`, `master`, `mainline`, `develop`, `dev`, `trunk`, `production`, `prod`, `live`, `stable`, `next`, `staging`, `uat`, `qa`, `gh-pages`, `release*`, `hotfix*`, `main.*` or origin's own default branch, in any case and any spelling (`HEAD:main`, `:main`, `+x:refs/heads/main`, `x:heads/main`), forced or deleted | refused | the long-lived branches are the owner's |
| a tag: `git push origin <name>`, `tag <name>`, `refs/tags/<name>` | allowed unless it matches `v[0-9]*` or `release*` | release tags are the owner's |
| `git push` with no remote or no branch named, `HEAD` or `@` with no destination, a variable, `$(…)`, a brace expansion (`{a,main}`), a glob or `*` in a refspec, an empty destination (`:`), a URL or a path as the remote | refused | the gate cannot tell where it lands: spell it out |
| `git push --mirror`, `--all`, `--branches`, `--tags`, `--follow-tags`, `--prune`, `--repo`, `--receive-pack`, `--exec`, `--recurse-submodules=on-demand` or `only`, an option the gate does not know (git takes abbreviations) | refused | each pushes more than the refs it names, or runs a program |
| `git fetch`, `pull`, `rebase`, `merge`, `cherry-pick`, `reset`, `revert`, `branch`, `tag`, `stash`, `worktree`, `checkout`, `switch`, `mv`, `rm`, `ls-remote` | allowed | local work, and reads |
| `git rebase -x`/`--exec` (any abbreviation), `git submodule foreach`, `git bisect run`, `git difftool`, `git mergetool`, `--upload-pack` (fetch, pull, ls-remote, clone), `git clone -u`, `--template` (clone, init), `git archive --remote`/`--exec` | refused | each runs a program the gate never sees |
| `git config` reads of any key | allowed | |
| `git config`, `git -c`, `--config-env`, `git clone -c`: setting `user.*`, `commit.*` (not `commit.template`, `commit.gpgSign` or a hook key), `core.autocrlf`, `core.filemode`, `core.ignorecase`, `core.longpaths`, `pull.*`, `fetch.*`, `rebase.autosquash`, `init.defaultBranch`, `merge.ff`, `push.autoSetupRemote`, `branch.autosetuprebase`, `diff.renames`, `color.*`, `column.*` | allowed, unless the key ends `.cmd`, `.command`, `.program`, `.driver`, `.clean`, `.smudge` or `.textconv` | |
| setting any other key (`credential.*`, `url.*`, `remote.*`, `core.pager`, `core.editor`, `core.sshCommand`, `core.hooksPath`, `core.fsmonitor`, `sequence.editor`, `gpg.*`, `diff.external`, `filter.*`, `alias.*`, `include*`, `init.templateDir`, `uploadpack.*`, `trailer.*`, …); `git config --edit`; renaming or removing a section; a `git config` option the gate does not know | refused | a key can redirect a push, swap the credential, or run a program |
| `git remote add` or `set-url` to a github.com repository of origin's owner | allowed | a fork or a second remote of the same owner |
| `git remote add` or `set-url` anywhere else; `set-url --push`, `--add`, `--delete`; `add --mirror`; `rename`, `remove`, `set-head`, `set-branches` | refused | pushes go where origin's owner is, and only there |
| `git credential …`, `git --exec-path=…`, a git subcommand the gate does not know (an alias, an extension) | refused | it prints the token, swaps git's own programs, or runs what the gate cannot read |
| a push, a remote change or a gh write run by another command (`xargs`, `timeout`, `env`, `find -exec`, `parallel`, `eval`) | refused | that command can hand it arguments the gate never sees |
| any command that names a path in a `.git` folder (as a path part, in any case, through `-C`, `--git-dir`, `--work-tree`, an option's value such as `of=`, `--output=` or `-o`, or a link on disk), and any redirection there: `cat`, `ls`, `cp`, `mv`, `tee`, `sort -o`, `uniq`, `tar -C`, `unzip -d`, `curl -o`, `wget -O`, `dd of=`, `ln -s`, `sed -i`, `git config --file .git/config`, `git -C .git …`, `cd .git`; the Write and Edit tools | refused | its config and hooks run code and redirect pushes |
| git's own reads naming it (`git status`, `log`, `diff`, `show`, `blame`, `rev-parse`, `ls-files`, `ls-tree`, `cat-file`, `branch --list`), unless they write a file there (`--output`); a name filter (`find -name .git -prune`, `grep --exclude-dir=.git`, `rg -g '!.git'`); a pattern or a commit message | allowed | they read, or the word is not a path |
| `gh pr create`, `edit`, `ready`, `comment`, `review` (comment or request changes), `view`, `list`, `diff`, `checks`, `close`, `reopen`, `status` | allowed | |
| `gh issue create`, `edit`, `comment`, `close`, `reopen`, `view`, `list`, `status` | allowed | |
| `gh run view`, `list`, `watch`, `rerun`; `gh workflow view`, `list`; `gh repo view`, `clone` | allowed | |
| `gh pr merge` (`--auto` included); `gh pr review --approve`, `-a` alone, in any short-flag cluster (`-ca`) or as `-a=…`; a `gh pr review` cluster the gate cannot read whole (`-bok`, `-cb ok`: give `-b` and `-F` on their own) | refused | the owner approves and merges |
| any gh write with `-R`/`--repo` naming another owner's repository; `GH_REPO=…`; a `gh pr`/`gh issue` write (comment, edit, close, reopen, review, ready) whose target is a URL of another owner's pull request or issue, or a URL off github.com (a number or a branch name is this repository's; a body or a closing comment is text, not a target) | refused | a session writes only to origin's owner; reads of other repositories run |
| `gh repo delete`, `edit`, `rename`, `archive`, `create`, `fork`, `transfer` | refused | the repository is the owner's |
| `gh secret`, `variable`, `ssh-key`, `gpg-key`, `auth`, `codespace`, `extension`, `alias`, `config`, reads included | refused | secrets, keys, the login, code the gate cannot read |
| any other gh subcommand | as outside the mode: a read runs (a card in Edit automatically), a write is refused | |
| `gh api` GET or HEAD | allowed | |
| `gh api` POST or PATCH to `repos/<origin's owner>/<r>/issues…` and `…/pulls…` (a review: comment or request changes); POST `…/git/refs` with `-f ref=refs/heads/<unprotected>`; PATCH `…/git/refs/heads/<unprotected>` | allowed | what a ticket's pull request needs |
| `gh api` DELETE anywhere; PUT; `graphql`; a path with `merge`, `merges`, `collaborators`, `invitations`, `hooks`, `keys`, `secrets`, `variables`, `protection`, `rulesets`, `environments`; a commit status (`…/statuses/<sha>`: one can pass a required check, so only CI reports them); a review with `event=APPROVE` (or an event it cannot read, `--input`); a write under another owner's `repos/<owner>/…`; any other write (`check-runs` included); a full URL, an encoded path or a variable in the path; `-X` twice; `git/refs` with `--input`; an option the gate does not know | refused | merging, approving, access, settings, and what the gate cannot read |
| a file gh sends (`gh api -F/-f/--field/--raw-field key=@file`, `--input file`, `gh pr`/`gh issue --body-file`) outside the session's folders, or anywhere in the host's state directory | refused | gh would upload it |
| `printenv`; `env` with no command; `set` with no arguments; `export`, `declare`, `typeset` with no names or with `-p`; `ps e`, `ps -E`; jq's `env` and `$ENV`; awk's `ENVIRON`; `/proc/*/environ` | refused | they print the environment, the token with it |
| `GH_TOKEN` named anywhere on the line (a quoted here-document's body is data and may name it; to search code for the name, use the Grep tool); `${!name}` | refused | git and gh read the token themselves |
| assigning `GITHUB_TOKEN`, `GH_ENTERPRISE_TOKEN`, `GITHUB_ENTERPRISE_TOKEN`, `GH_HOST`, `GH_CONFIG_DIR`, `GH_REPO`, `GIT_CONFIG*`, `GIT_ASKPASS`, `SSH_ASKPASS`, `GIT_SSH`, `GIT_SSH_COMMAND`, `GIT_EXEC_PATH`, `GIT_DIR`, `GIT_WORK_TREE`, `GIT_NAMESPACE`, `GIT_EXTERNAL_DIFF`, `GIT_PAGER`, `GIT_EDITOR`, `GIT_SEQUENCE_EDITOR`, `GIT_PROXY_COMMAND`, `GIT_ALLOW_PROTOCOL`, `GIT_TRACE*`, `GIT_CURL_VERBOSE`, `HOME` or `XDG_CONFIG_HOME` | refused | they swap the credential, or where git and gh find their config, programs or repository |

Every refusal reads `never allowed in a session: '<command>' — <rule> (dev-box mode)`,
which the backend files as a refusal by the gate, never as a held command. Everything
else the gate does is unchanged: paths, `..`, awk and sed programs, `rg --pre`, the
ask-list. With the mode off the gate is exactly what it was. The pull request body
goes in a quoted here-document (`--body-file - <<'EOF'`): an inline `--body` that
mentions a `.env` name is held, like any command that touches one. Without
`GIT_EDITOR` or `core.editor`, finish a rebase or a merge with `--no-edit`
(`git commit --no-edit`, `git merge --no-edit`) rather than an editor.

### Residual risk

What dev-box mode does not stop, and what it assumes:
- **GitHub's rules are the wall for the default branch.** The gate refuses the pushes
  it can read; a ruleset with admin bypass "pull requests only" is what refuses the
  rest, from any program.
- **The gate reads command lines, not programs.** `python x.py`, `node`, `make`,
  `npm run`, `pytest` (a `conftest.py`), a shell script, and `bash x.sh` in Auto mode run
  code the session may have written, with `GH_TOKEN` in its environment and the GitHub
  hosts open. Such code can do anything the token allows: push any unprotected branch,
  comment, label, open and close pull requests and issues, re-run workflows.
- **Any pushed branch runs CI**, with the secrets the repository's workflows hand to
  branch builds.
- **The session can comment, label and re-run workflows** on the owner's repositories,
  in its own name, which is the owner's.
- **Dev-box assumes you review every pull request,** workflow changes included, before
  you merge it.

What the token must be, so the rest holds:
- a fine-grained personal access token of your own account;
- repository access: only the named repositories Auto works on;
- permissions: Contents, Pull requests and Issues, read and write (Metadata read comes
  with them); not Workflows, Administration or Secrets, so GitHub refuses a push that
  changes `.github/workflows` and any change to settings, access or secrets;
- an expiry of 90 days or less, and the file replaced when you rotate it.

### What redaction covers

The host replaces the token's exact value with `[GH_TOKEN redacted]` in:
- the session's `terminal.log` and the output tail a result quotes, a value split
  between two reads of the terminal included;
- every event it sends the ticket: tool subjects and reasons, notifications, held
  commands, the plan;
- the result: the final text, the error, each refusal's command;
- `plan.md` in the deliverables folder.

It cannot reach:
- Claude Code's own transcript (`~/.claude/projects/…/<session>.jsonl`). Claude Code
  writes it; the host only reads it (the usage, and the last message, redacted on its
  way out) and sends its path;
- what the model sends to Anthropic, and what Claude Code shows in its own window;
- a file the session writes, a deliverable it leaves, a commit or a pull request it
  pushes (GitHub's secret scanning is the net there);
- the token in another form: part of it, encoded, or broken up on the screen by a
  line wrap or a colour code.

### Setting up GitHub (once)

1. On your own GitHub account, create a fine-grained personal access token as the
   requirements above say: resource owner the account or organisation that owns the
   repositories (an organisation may have to allow fine-grained tokens and approve this
   one), only those repositories, Contents, Pull requests and Issues read and write,
   nothing else, 90 days.
2. On each of those repositories, add a ruleset for the default branch (and for
   `release*` and `hotfix*` branches, and for release tags `v*`): require a pull request
   with an approval, block force pushes and deletion, and set the bypass for
   repository admins to **"pull requests only"** (never "always"), so GitHub refuses a
   direct push to the default branch even from your own admin account. Leave no one else
   on the bypass list.
3. With only those permissions `gh run …` answers 403 (it needs Actions read). Grant
   Actions read only if you want sessions to use it; never Actions write, and never
   Commit statuses write (the gate refuses commit statuses anyway).
4. The session's commits carry your git identity (step 3 of *Turning it on*), signed off
   with `git commit -s`.

Not verified on a live machine yet: Claude Code's sandbox keeps `.git/config`
read-only, so `git push -u` may push the branch but fail to record its upstream
(the push itself lands; `gh pr create --head <branch>` does not need the upstream).
`gh run view --log` fetches from Actions log hosts that are not on the list above.

## GitHub Copilot CLI (PRD-253)

**Install and log in.** GitHub Copilot CLI 1.0.70 or later, the first version
whose hooks fail closed: `brew install copilot-cli` (a standalone binary) or
`npm install -g @github/copilot`. Then run `copilot login` with the account that
holds your Copilot seat. A `gh auth login` to that account also works: Copilot
asks `gh` for the token itself.

Two kinds of login are refused, because sessions never carry a token and the host
never copies one:
- a login that exists only as an environment token (`COPILOT_GITHUB_TOKEN`,
  `GH_TOKEN`, `GITHUB_TOKEN`);
- a plaintext token in `~/.copilot/config.json`.

Settings → Session mode shows the account each host runs Copilot as (`login`) and
how it logs in (`copilot`: its own login, with the token in the OS credential
store; or `gh`).

**How a turn runs.** Each turn is one `copilot -p` process on the host's
pseudo-terminal, and the process exit ends the turn. GitHub documents `-p` for
programmatic use and bills it the same way as an interactive prompt (premium
requests, or AI credits).

```
copilot -p "<pointer>" (--session-id <uuid> | --resume <id>) --add-dir <session dir> [--add-dir <deliverables>]
        [--model M] [--name "automatos #N"] [--worktree automatos-N] [--additional-mcp-config @<host config>/mcp.json]
        --no-ask-user --disable-builtin-mcps --no-remote --no-auto-update
```

- **No allow flag, ever.** In `-p`, Copilot itself refuses any call that would
  need approval, so a call runs only when the gate allows it. A missing hook, a
  crashed shim or a timed-out hook therefore ends in a refusal, never in an
  allowed call. Every allow flag (`--allow-all-tools`, `--yolo`, `--allow-tool`,
  …) is on the preset's forbidden list, and `COPILOT_ALLOW_ALL` is stripped.
- **The agent's own home.** `COPILOT_HOME` is
  `~/.automatos/cli-host/agents/<agent>/.copilot`, rebuilt on every spawn. It
  holds three files:
  - `config.json`: your account pointer, and no trusted folder. In `-p`, an
    untrusted folder keeps repository hooks, workspace MCP servers and
    extensions out.
  - `settings.json`: memory, auto-update, tips and the silent model switch off,
    plus your own co-author and proxy settings.
  - `hooks/automatos.json`: our hooks, in Claude's format. Copilot answers them
    in Claude's shape.

  Your own `~/.copilot` is never written, and your MCP servers never come along.
  The home is per agent, not per ticket, because Copilot keeps its session index
  there and `--resume` needs it.
- **The soul and the ticket** ride the first prompt (`UserPromptSubmit` →
  `additionalContext`), because Copilot has no system-prompt flag.
- **The gate reads Copilot's tools** (`bash`, `view`, `create`, `edit`,
  `apply_patch`, `grep`, `glob`, `web_fetch`, …) the way it reads Claude's.
  Copilot's own plan mode, subagents and other agent tools are denied. Plan is
  the plan turn, as on every CLI.
- **Held calls.** The shim waits up to 560 s for your answer, and Copilot's hook
  timeout is 600 s. A Copilot hook that times out lets the call through to
  Copilot's own check, so the shim always answers first.
- **The Automatos tools.** They come in as an HTTP MCP server, from a 0600 file
  in the session folder that is removed when the turn ends.
  - GitHub's own MCP server is off (`--disable-builtin-mcps`): it would let a
    session write to GitHub with your token, outside the gate.
  - If your organisation's MCP policy allows only registry servers, Copilot
    refuses ours. The ticket then says the session ran without the Automatos
    tools.
- **Usage.** The host reads tokens per model, AI credits and premium requests
  from the session record (`session-state/<id>/events.jsonl`). They are booked
  as your plan's usage, never as a price. Running out of AI credits, or hitting
  a rate limit, pauses the host for Copilot and puts the ticket back in the
  queue.
- **Taking over.** The ticket's Runtime Canvas terminal runs
  `copilot --resume <id>` in the agent's home, with you at the keyboard. Our
  hooks stand aside there.

**The sandbox.** Copilot sandboxes its own shell commands (Seatbelt on macOS,
bubblewrap on Linux; still experimental in 1.0.91). When the host sandboxes, the
agent's `settings.json` turns that sandbox on, with these limits:
- writes go only to the working folder and the session's folders;
- the credential stores, the platform's secrets and the host's state are
  unreadable;
- there is no bypass, no git or gh credentials and no keychain;
- outbound network reaches only the allowed hosts, never the local network.

The host refuses Copilot (`copilot_sandbox_unavailable`) on a machine without
the prerequisites:
- macOS: `sandbox-exec`;
- Linux: bubblewrap 0.5 or later, slirp4netns, util-linux 2.35 or later,
  iptables and `/dev/net/tun`.

`--no-session-sandbox` turns the sandbox off on a host that is already isolated.

**Refusals.** Settings shows each one with its sentence. A Copilot ticket waits
for a host that serves Copilot.

| Code | When | What to do |
|---|---|---|
| `copilot_missing` | No `copilot` on your PATH | Install it (above) |
| `copilot_too_old` | Older than 1.0.70 | `copilot update` |
| `copilot_not_logged_in` | No Copilot login and no `gh` login | `copilot login`, or `gh auth login` with an account that has a Copilot seat |
| `copilot_plaintext_token` | The login is a plaintext token in `config.json`, and `gh` is not logged in | Turn on the OS credential store (the macOS Keychain; on Linux or WSL2, a Secret Service such as gnome-keyring) and run `copilot login` again |
| `copilot_managed_hooks_only` | A managed policy (`/etc/github-copilot/policy.d/*.json`) sets `allowManagedHooksOnly` | Ask your Copilot administrator to allow user hooks |
| `copilot_sandbox_unavailable` | The host sandboxes and a prerequisite is missing | Install it, or use `--no-session-sandbox` on an isolated host |
| `copilot_hooks_disabled_here` | Per ticket: the repository's `.github/copilot/settings.json` (or `settings.local.json`) sets `disableAllHooks` | Remove the setting, or give the agent another folder |

**What an organisation administrator must allow:**
- **Copilot CLI** for the users (the Copilot CLI policy).
- **The models** the agents name, enabled at the enterprise or organisation
  level. "No model available. Check policy enablement…" is an error on the
  ticket, not a pause.
- **User hooks.** Under `allowManagedHooksOnly` no hook of ours loads, so the
  host refuses Copilot.
- **The Automatos MCP server,** where the MCP policy allows only registry
  servers. Otherwise sessions run without the Automatos tools.
- **The sandbox prerequisites** above, on Linux machines.

## Antigravity CLI (PRD-283)

Antigravity (`agy` 1.5.20+, macOS and Linux) runs on the hooks tier with your
own Google account sign-in (`agy` interactively once). API-key mode
(`modelProvider: "gemini"` in `~/.gemini/antigravity-cli/settings.json`) is
refused before spawn.

- **Per-session isolation.** The host never writes to your repository or to
  `~/.gemini/`. Each turn gets an ephemeral plugin directory under
  `~/.automatos/cli-host/sessions/.host-config/<ticket>/` (`0700`, inside `off_limits` and
  deleted on turn end and host startup) holding session-only `settings.json`
  (passed via `--settings`, pinning `agentMode: ""` and
  `toolPermission: "request-review"`), `hooks.json` (all five lifecycle events),
  and `mcp_config.json` (`0600`, Streamable HTTP bridge with the ticket's
  bearer token). The working directory is omitted from `trustedWorkspaces`.
- **Fail-closed gate & MCP.** `PreToolUse` answers `{"decision": "auto_approve"}`
  or `{"decision": "deny", "reason": "..."}`. Under `request-review`, any hook
  failure or timeout fails closed. Only `call_mcp_tool` targeting
  `automatos_automatos` with a tool listed on the ticket is allowed; personal
  MCP servers stay denied.
- **Continuity, usage & takeover.** Resumed turns run `agy --resume <id>`
  (which omits `SessionStart`; `PreInvocation` proves the gate and snapshots
  prior tokens so only the turn's delta is booked). Token usage is read from
  `~/.gemini/antigravity-cli/brain/<id>/.system_generated/logs/transcript_full.jsonl`
  and billed as subscription usage (`$0`). Runtime Canvas takeover runs
  `agy --resume <id>`.
- **Usage limits.** When a model's quota runs out (`You have exhausted your
  quota on this model.`, or a `QUOTA_EXHAUSTED` reason) or `agy` reports a
  rate limit, the host pauses Antigravity, puts the ticket back in the queue
  and checks again after 15 minutes: the host reads no reset time from `agy`.
  An organisation's empty prepaid balance is not a pause: it is an error the
  operator has to fix.
- **The sandbox.** `--sandbox` + `enableTerminalSandbox: true` denies
  `read_file(<plugin_dir>)` plus platform secret paths. On macOS it uses
  `sandbox-exec` (Seatbelt); on Linux `agy` runs its own built-in `exebox`
  unprivileged user-namespace sandbox (no `bwrap` or `socat` needed, though
  Ubuntu 24.04+ with `kernel.apparmor_restrict_unprivileged_userns = 1` needs
  an AppArmor profile granting `userns` to the `agy` binary or setting that
  sysctl to `0`). `--no-session-sandbox` disables it on an already-isolated
  host. Native Windows stays gated (`antigravity_platform_unverified`) until
  its sandbox, ConPTY, and ACLs are verified (PRD-283 S2.2).

| Code | When | What to do |
|---|---|---|
| `antigravity_platform_unverified` | Host OS is not macOS or Linux | Run the host on macOS or Linux (WSL2 may work on Windows, not yet verified): native Windows is not verified yet |
| `antigravity_missing` | No `agy` on your PATH | Install Antigravity CLI (`brew install --cask antigravity-cli` or installer) |
| `antigravity_too_old` | Older than 1.5.20 | Update `agy` |
| `antigravity_api_key_mode` | `settings.json` sets `modelProvider: "gemini"` | Switch back to Google account sign-in |
| `antigravity_not_logged_in` | No `~/.gemini/antigravity-cli/installation_id` | Run `agy` once and sign in |
| `antigravity_sandbox_unavailable` | Sandboxing enabled and OS prerequisites missing | macOS: install Xcode Command Line Tools (`sandbox-exec`). Linux: enable unprivileged user namespaces (on Ubuntu 24.04+, add an AppArmor `userns` profile for `agy` or set `kernel.apparmor_restrict_unprivileged_userns=0`). Or pass `--no-session-sandbox` on an isolated host |

## Review, and where held commands appear

Only a held command forces review (PRD-245 S0.3, built in the backend lane): a
ticket lands in `review` when a hold expired or you denied it. A refused read
outside the roots, an unknown tool or a denied TUI prompt is recorded on the
ticket and does not force review. Held commands appear on the ticket's Canvas
card today and, once the backend lane lands, in the Questions tab, the bell and
the Telegram bridge — answered from either place, the same hold resolves.

## Deliverables

The ticket names the folder: `<default root>/sessions/<ticket>/` — the
`--default-root`, which `make cli-host` sets to `AUTOMATOS_WORKSPACE_DIR`, the
folder the backend maps into the workspace volume. On the turn's end the host
copies whatever the session wrote inside its own ticket folder
(`~/.automatos/cli-host/sessions/<ticket>/`, minus the host's own files — by name,
and by content against them and the launch config, so a copy under another
name is not landed either) into that
folder — names kept, an earlier copy overwritten, one failed copy a warning —
and reports the copies in `files_touched`, so the backend registers them as
Deliverables exactly as it does for files written there directly. A host with
no default root copies nothing.

## The invariant it keeps (PRD-234 §Terms)

- the unmodified CLI from your login-shell `PATH` (or `--cli-binary claude=/path`);
  nothing bundled or patched;
- your own login (`claude login`, `codex login`, `copilot login` or `gh`); no
  credential is ever read, copied or set — with one exception you choose: the
  GitHub token of [dev-box mode](#dev-box-mode-the-session-publishes-its-own-work);
  `CLAUDE_CONFIG_DIR` is never overridden;
- no identity games: each preset names the keys and session markers stripped from
  its session environment (`ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL`,
  `CLAUDE_CODE_ENTRYPOINT`, every `CLAUDE*` marker for Claude Code); the Canvas
  terminal's shell gets the union over every CLI;
- only the surface each vendor keeps on your plan: interactive sessions for
  Claude Code and Codex, `copilot -p` for GitHub Copilot (GitHub documents it for
  programmatic use and bills it like an interactive prompt). No other headless
  mode, server or remote control, ever: each preset names the flags that would be
  one;
- one user, one machine; the host refuses any backend that is not the local
  edition with `CLI_RUNTIME_ENABLED=true`.

## Files

| Path | Purpose |
|---|---|
| `~/.automatos/cli-host/host.json` (0600) | the host token minted at pairing — the only secret the host makes |
| `~/.automatos/cli-host/agent-github-token` (0600) | dev-box mode only: the GitHub token sessions push with, which you put there |
| `~/.automatos/cli-host/allowlist.json` | directories sessions may work in |
| `~/.automatos/cli-host/sessions.json` | process table (killed on the next start if left behind) |
| `~/.automatos/cli-host/refused-results/` (0600 files) | a session's full result the backend would not accept (too large, say); the ticket shows an error naming the file |
| `~/.automatos/cli-host/hooks.sock` | the loopback socket hooks talk to (on Windows: a named pipe with a random name, both ends holding a per-start key) |
| `~/.automatos/cli-host/sessions/<ticket>/` | ticket, system prompt, settings, terminal log for one session; what the session writes here is copied to the deliverables folder |
| `~/.automatos/cli-host/agents/<agent>/.codex`, `.copilot` | an agent's own config home for Codex and GitHub Copilot: rebuilt on every spawn, never holding a token; the CLI's session index lives here |
| `<default root>/sessions/<ticket>/` | the ticket's deliverables folder (the backend registers what lands here) |

## Tests

`pytest -q tests` (from this directory). `tests/fake_claude.py` stands in for the
CLI: it refuses forbidden arguments, fires the hooks from the settings file,
writes a transcript where Claude Code would, and idles until terminated — so the
whole loop runs in CI without a real session or a subscription. Every CLI gets
such a fake, in *its* vocabulary and transcript shape, when its adapter lands:
`tests/fake_codex.py`, `tests/fake_copilot.py` (`copilot -p` with Claude-format
hooks that fail open on a timeout, as the real CLI's do, and the `events.jsonl`
session record), and `tests/fake_antigravity.py` (`agy -p` with camelCase
protojson hooks, fail-closed `request-review` semantics, and
`transcript_full.jsonl`).

## Adding a CLI

The checklist is §10 of the design doc. In short: classify its tier and how a
turn ends; check it has a first-party login for the operator's own plan; add its
`CliPreset` row; write `adapters/<cli>.py` only if its preset cannot say where its
hook config lives or how its payloads translate; add `tests/fake_<cli>.py`; add
its id to `orchestrator/core/cli_presets.py` (a parity test keeps the two in step).
Nothing in `host.py`, nothing in the backend lane, nothing in the frontend.
