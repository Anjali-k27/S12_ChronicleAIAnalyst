# Chronicle — Final Session (14.3): Fallback Cascade, Circuit Breaker & the Cut Cable Drill

Chronicle is a personal-data analyst built on a 5-agent LangGraph swarm
(Ingestion → Pattern → Timeline → Brutality → Synthesis) that reads across
Spotify, finance, fitness, GitHub, and journal data to produce an honest,
non-sugar-coated brief about what your own data actually says about you.

**This is the last session of a 14-week / 12-folder build.** Session 14.3
adds `fallback_cascade.py` — a three-tier provider cascade with a real
circuit breaker, a mid-stream hot-swap that never drops the user's SSE
connection, and a capstone red-team test ("Cut Cable") that proves the
whole stack survives a live provider failure — plus three new tripwires
in the Session 13.3 monitoring daemon that watch the cascade itself.

**This README lives at the repo root. The actual application — every
file and command mentioned below — is one level down, in the `chronicle/`
subdirectory.** That split matters most in §3 (cloning) — read it
carefully, it's the #1 place people get lost.

---

## Part I — The Conclusion

### What got built

Twelve sessions ago this repo was a single Python script that fired five
prompts at Gemini and printed the responses. What ships today:

- A **compiled LangGraph swarm** (`agent.py`) — five agents with locked
  inference tiers, each with a defined role, running behind a real
  **FastAPI gateway** (`api.py`) with sync, async-job, and SSE-streaming
  endpoints.
- **Five live MCP data-source servers** (`mcp_servers/`) the swarm calls
  mid-reasoning, with a calibration-dataset fallback so the app never
  hard-fails just because a data source is offline.
- **Full OpenTelemetry tracing** (`otel_setup.py`) into a real **Arize
  Phoenix** instance, plus an **LLM-as-Judge pipeline**
  (`judge_pipeline.py`) that grades completed traces on tool-correctness,
  politeness, and PII-safety.
- An **SRE-style monitoring daemon** (`monitoring_daemon.py`) that turns
  those traces into paged incidents against named SLOs — tool
  hallucination, latency, token burn rate, judge-score regression, cache
  collapse, routing drift, and — as of today — **cascade health**.
- A **semantic cache** (`semantic_cache.py`) in front of the swarm with a
  FinOps cost model that turns cache hit rate into a monthly dollar
  figure.
- A **dynamic model router** (`model_router.py`) that assigns each agent
  a cost tier and tracks spend against a virtual-key budget.
- And, as of this session, a **fallback cascade** (`fallback_cascade.py`):
  when the primary model tier fails mid-response, the user's stream
  doesn't die — it hot-swaps to the next tier inside the *same* HTTP
  connection, a circuit breaker stops hammering a provider that's
  genuinely down, and every one of those decisions is now something the
  monitoring daemon can page on.

### Why this design holds together

Every session in this build added exactly one production concern on top
of the last one, and never removed anything the prior session relied on:
compiled graph → gateway → streaming → live data → async jobs → tracing
→ automated grading → paging → cost control → routing → **resilience**.
The reason Session 14.3 sits last isn't arbitrary — resilience is only a
meaningful thing to build *after* you have something worth being
resilient about (a real swarm, real cost model, real SLOs to protect).
Fixing failure modes before the thing you're protecting exists is
theater; this session is the payoff of the eleven before it.

### What's genuinely new here vs. what's still a teaching stub

To be direct about scope, since a capstone README is a bad place to
overclaim: `fallback_cascade.py` is a **self-contained, independently
verified reference implementation** — it is not (yet) spliced into
`agent.py`'s live LangGraph nodes the way `model_router.py` was in
Session 14.2. Run it on its own (`python fallback_cascade.py`); it
proves the cascade, breaker, and hot-swap all work correctly against a
live Gemini stream. Wiring `FallbackRouter`/`CircuitBreaker` into every
agent node's actual model call is the natural next PR, not something
silently claimed as done here. The running gateway's `/health` endpoint
and its UI "Gateway" card will keep honestly reporting `"session": "14.2"`
for that reason — that number reflects what's actually live-wired into
request handling, not which session folder you're standing in. The two
new `monitoring_daemon.py` tripwires (`fallback_rate_spike`,
`circuit_open_primary`, `cascade_firing_constantly`), by contrast, are
fully live in `tick()` today — they just stay dormant until spans start
carrying `fallback_tier`/`circuit_state` attributes, exactly like the
existing cache and routing checks stay dormant pre-warm-up.

### A bug this session found and fixed

`fallback_cascade.py`'s tier bookkeeping was originally keyed by *model
name*. That's a real bug the moment two tiers intentionally share one
underlying model (which they do here — `secondary` and `tertiary_local_vLLM`
both resolve to `gemini-2.5-flash`, since this repo has no second
provider's API key to wire up a genuinely distinct tertiary tier): the
dict silently merged their labels and counters, so the Cut Cable drill
could detect a fallback firing but couldn't tell you *which* tier caught
it. Fixed by keying `FallbackRouter`, `cascade_stream`, and
`aggregate_health` by **tier position** (`TIER_ORDER = ["primary",
"secondary", "tertiary_local_vLLM"]`) instead of by model string — see
`fallback_cascade.py`'s top-of-file comment for the full explanation.
Also: `gemini-2.5-pro` (the spec's original frontier model) now 404s
with "no longer available to new users" on fresh API keys — same issue
`model_router.py` already worked around in Session 14.2. The frontier
tier here now points at `gemini-pro-latest` for the same reason.

---

## Part II — How This Project Was Built, Session by Session

Each row is one session's single production concern, the file it lives
in, and the one sentence that explains why it had to come in that order.

| # | Session | Adds | Key file | Why it had to come here |
|---|---|---|---|---|
| 1 | **S11.1** Inference | The base 5-agent concurrent inference call | `agent.py` | Nothing else works without a working model call first |
| 2 | **S11.2** Quantization | Per-agent precision (fp16/int8/int4) tiers | `agent.py` | You can't size hardware until you know what precision each agent needs |
| 3 | **S11.3** GPU Allocation | VRAM budgeting, OOM safety checks, colocation | `agent.py` | Quantization decisions only matter once you're deciding what GPU to rent |
| 4 | **S12.1** Gateway + MCP | FastAPI gateway, LangGraph `.compile()`, first MCP client | `api.py`, `agent.py` | The swarm needs to be a service before it needs to stream or queue |
| 5 | **S12.2** Streaming | Server-Sent Events for live agent handoffs | `api.py`, `stream_schemas.py` | A 60–90s blocking call is a bad HTTP API; users need to see it working |
| 6 | **S12.3** Queuing | 5 real MCP servers, async job queue | `mcp_servers/`, `job_store.py` | Live data sources need somewhere to run, and long jobs need to survive a dropped connection |
| 7 | **S13.1** Tracing | OpenTelemetry spans → Arize Phoenix | `otel_setup.py` | You can't debug a 5-agent swarm's failures without seeing every span |
| 8 | **S13.2** Judge | LLM-as-Judge grading of completed traces | `judge_pipeline.py` | Once you can see traces, you can grade them automatically instead of eyeballing |
| 9 | **S13.3** Monitoring | SRE-style SLOs + tripwires + on-call routing | `monitoring_daemon.py` | Judge scores and traces are only useful if a human gets paged when they degrade |
| 10 | **S14.1** Semantic Cache | Embedding cache + FinOps cost model | `semantic_cache.py` | Once you're monitoring cost/latency, caching is the first lever to pull |
| 11 | **S14.2** Model Router | Dynamic per-agent tiering + virtual-key budgets | `model_router.py` | Cost control needs a router before it needs a budget enforcer |
| 12 | **S14.3** Fallback Cascade *(this session)* | 3-tier cascade, circuit breaker, mid-stream hot-swap, Cut Cable drill | `fallback_cascade.py` | Routing to a cheaper tier only matters if the system also survives that tier failing |

**The thesis this table is trying to prove:** every session's addition was
a strict prerequisite for the next one. Streaming needed a gateway.
Tracing needed something to trace. Cost control needed something worth
being cheap about. Resilience needed something worth protecting. That's
also why nothing gets deleted between sessions — Session 14.3 does not
remove or replace anything from Sessions 1–11, it only adds a new failure
boundary on top.

---

## Part III — Get It Running

### 0. Read this first (the 5 mistakes everyone makes)

If you only read one section before typing anything, read this one.

1. **There are two `cd`s, not one.** Cloning the repo puts you in the
   repo root — but every command below needs to run one level deeper,
   inside `chronicle/`. So it's always: `cd <repo-you-cloned>` then
   `cd chronicle`, not just one or the other. Every command below
   assumes your terminal's current directory *is* `chronicle/` — the one
   with `agent.py`, `api.py`, `fallback_cascade.py`, `Dockerfile` in it,
   **not** the one with just this `README.md` and a `chronicle/` folder
   in it. If a command says "file not found" or "No such file or
   directory", this is almost always why. Run `pwd && ls` to check — if
   `ls` doesn't show `agent.py`, you're one `cd chronicle` short.
2. **`.env.example` is a template, not your config.** Copying it is not
   enough — you must open `.env` afterward and paste in a *real* Gemini
   key. If you skip this, everything fails with
   `GEMINI_API_KEY environment variable is not set` or a 401 from Google.
3. **Don't wrap the key in quotes, and don't leave a trailing space.**
   Correct: `GEMINI_API_KEY=AIzaSyXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX`
   Wrong: `GEMINI_API_KEY="AIzaSy..."` or `GEMINI_API_KEY = AIzaSy...`
   A real Gemini key starts with `AIza`. If yours doesn't, you copied the
   wrong thing.
4. **Docker Desktop (or the Docker daemon) must actually be running**
   before any `docker` command — not just installed. If every `docker`
   command errors with something like `Cannot connect to the Docker
   daemon`, open Docker Desktop and wait for it to say "running" before
   retrying.
5. **Pick ONE of §6a or §6b, not both at once.** They both want ports
   6006 and 8000. If you've run one and want to try the other, stop the
   first one first (`Ctrl+C` for §6a, `docker compose down` for §6b) —
   see §10 if a port still won't free up.

### 1. Prerequisites

Check each of these actually returns something before moving on —
don't assume:

```bash
python3 --version   # must print 3.11 or higher (3.12 confirmed working)
git --version        # any recent version
docker --version && docker compose version   # only needed for §6b
```

Everything else — FastAPI, LangGraph, OpenTelemetry, Arize Phoenix, the
Google Gemini SDK — is a Python package installed automatically into a
project-local virtual environment in §5/§6; there is nothing else to
install by hand system-wide besides Python, Git, and (optionally) Docker.

- A free Gemini API key — go to [aistudio.google.com](https://aistudio.google.com),
  click "Get API key" → "Create API key". It's free, no credit card.

### 2. What you're cloning (map it before you touch a terminal)

```
chronicle-app/                    ← repo root: where `git clone` puts you
├── README.md                     ← this file
└── chronicle/                    ← where you `cd` to for every command below
    ├── agent.py                  # LangGraph swarm: 5 agent nodes + graph builder (S11–S12)
    ├── api.py                    # FastAPI gateway: sync/async/SSE endpoints (S12.1–S12.3)
    ├── otel_setup.py             # OTel tracer + Phoenix exporter config (S13.1)
    ├── judge_pipeline.py         # LLM-as-judge grading (S13.2)
    ├── monitoring_daemon.py      # SLOs + tripwires + on-call paging (S13.3, extended S14.3)
    ├── semantic_cache.py         # Embedding cache + FinOps cost model (S14.1)
    ├── model_router.py           # Dynamic model tiering + virtual-key budgets (S14.2)
    ├── fallback_cascade.py       # Cascade + circuit breaker + Cut Cable drill (S14.3 — this session)
    ├── job_store.py              # In-memory async job state machine
    ├── stream_schemas.py         # Typed SSE event schemas
    ├── mcp_servers/              # 5 standalone MCP data-source servers + start_all.sh
    ├── index.html                # Chronicle UI
    ├── run_dev.sh                # One-shot local dev launcher (venv + MCP + Phoenix + API)
    ├── Dockerfile                # api container image
    ├── docker-compose.yml        # phoenix + api + ui stack
    ├── requirements.txt          # every Python dependency, pinned to minimum versions
    ├── .env.example               # template — copy to .env, then edit it
    └── .gitignore
```

Nothing above needs to be created by hand — cloning gets you all of it.
The only thing you personally create is `.env` (§4), and the only things
generated automatically the first time you run something are `.venv/`
(a local virtual environment, §5/§6) and Docker images (§6b only).

### 3. Clone the repo

Copy-paste this whole block, don't split it up — it clones, then moves
straight into the actual app directory in one go:

```bash
git clone <your-fork-or-repo-url> chronicle-app
cd chronicle-app/chronicle
```

That's **two directories deep** from wherever you ran `git clone`:
`chronicle-app/` (the repo you just cloned, holding this `README.md`)
→ `chronicle/` (the actual app — every file and command in the rest of
this guide lives here).

**Check it worked — run this exact command:**

```bash
pwd && ls agent.py api.py fallback_cascade.py Dockerfile requirements.txt
```

You should see all five filenames echoed back with no `No such file or
directory` errors, and `pwd` should end in `.../chronicle-app/chronicle`
(not `.../chronicle-app`). If `ls` errors on any of those five files,
you stopped one directory too early — run `cd chronicle` one more time
and re-check.

**Common mistake:** running `cd chronicle-app` and stopping there, then
trying to run `./run_dev.sh` or `python agent.py` — those files aren't
in `chronicle-app/`, they're in `chronicle-app/chronicle/`. If you see
"No such file or directory" for a file you're 100% sure exists in this
repo, this is why — you're one level too shallow.

(If you received this as a plain directory rather than a git remote —
someone handed you a folder instead of a URL — skip `git clone`. Find
where that folder's `README.md` (this file) sits, then `cd` from there
into its `chronicle/` subdirectory the same way, and run the same check
above.)

### 4. Configure your environment

```bash
cp .env.example .env
```

Now **open `.env` in an editor** (not just run the command and move on —
you have to actually edit the file) and replace the placeholder line:

```
GEMINI_API_KEY=your_actual_key_here
```

with your real key, no quotes, no extra spaces:

```
GEMINI_API_KEY=AIzaSyXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX
```

Save the file. **Check it worked:**

```bash
grep GEMINI_API_KEY .env
```

should print your real key, not `your_actual_key_here`, and it should
start with `AIza`. If it still says `your_actual_key_here`, you saved to
the wrong file or forgot to save.

`.env` is git-ignored — it will never accidentally get committed as long
as you don't rename it.

> **Note on model choice:** the frontier/primary tier throughout this
> repo (`model_router.py`'s `PRIMARY_MODEL`, `fallback_cascade.py`'s
> `FRONTIER`) points at `gemini-pro-latest`, not a pinned
> `gemini-2.5-pro` — Google deprecated `gemini-2.5-pro` for new API keys
> (`404: no longer available to new users`). If your key predates that
> cutoff and you'd rather pin a specific model, you can change it, but
> verify the model name against
> `GET https://generativelanguage.googleapis.com/v1beta/models?key=...`
> first. In `model_router.py`, a stale pin fails silently (empty
> `honest_analysis`/`final_brief`, not an exception) because its HTTP
> shim swallows non-2xx bodies. In `fallback_cascade.py`, a stale pin
> fails loudly (the cascade catches it and falls over to the next tier,
> which is the entire point) — so if you see the Cut Cable drill's
> primary tier fail on *every* run instead of only when the drill
> injects the failure, this is the first thing to check.

### 5. Run the automated verification suite (no server needed)

Every infrastructure file carries its own standalone verification suite
— no test framework, no server running, just run the file. Each prints a
pass/fail table and exits non-zero on failure.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -q -r requirements.txt
export $(grep -v '^#' .env | xargs)   # loads GEMINI_API_KEY into the shell

python semantic_cache.py       # 6/6 — cache freshness, policy versioning, cost model
python judge_pipeline.py       # LLM-as-judge against a seeded trace (live Gemini call)
python model_router.py         # 8/8 — tier routing, virtual keys, FinOps ledger, live routing demo
python monitoring_daemon.py    # SLO tripwires + a synthetic degradation demo (13.3, extended 14.3)
python fallback_cascade.py     # 7/7 — circuit breaker states, cascade, Cut Cable drill (live Gemini stream)
python agent.py                 # 18/18 — full LangGraph swarm, OTel, async job queue, judge (live, ~3–4 min)
```

Every line above should end with something like `✓ Session X.Y
VERIFIED`, `✓ ... COMPLETE`, or a table showing all checks passed. If a
run ends with a ✗ and `Fix failing checks before proceeding`, read the
specific check that failed — the note under it usually says exactly what
mismatched.

`fallback_cascade.py`'s run ends with the literal line **`You now own
the stack.`** — that is this repo's intentional "the 14-week curriculum
is complete" marker, not an error or a joke that got left in.

If Phoenix isn't running when you run these standalone, you'll see
`Transient error ... Connection refused` lines from the OTel exporter —
harmless (spans just don't get exported) and does not fail any check.
Start Phoenix first (`python -m phoenix.server.main serve`, or use §6a /
§6b below) to avoid the noise.

`agent.py`'s suite is the slowest (a few minutes; makes real Gemini calls
through the full 5-agent graph twice, plus a judge call).
`fallback_cascade.py`'s Cut Cable drill makes one live streaming call
that runs until a full multi-hundred-token response completes across two
tiers — usually well under a minute.

### 6. Run the full app — pick ONE of these two ways

#### 6a. Local, one-shot (`run_dev.sh`) — recommended for development

Brings up everything in the right order: venv, the 5 MCP servers
(ports 3001–3005), Phoenix (port 6006), then the API + UI (port 8000),
in the foreground.

```bash
./run_dev.sh
```

If you get `Permission denied`, the script isn't marked executable —
run `chmod +x run_dev.sh` once, then try again.

First run creates `.venv` and installs `requirements.txt` for you (skip
this if you already did §5 — it reuses the same `.venv`). If `.env`
doesn't exist yet it copies `.env.example` and **stops** — this is
expected, it's waiting for you to do §4, then re-run. `Ctrl+C` stops
everything this script started. Re-running is safe; it skips any port
already listening.

The very first run can take up to ~90s waiting on Phoenix specifically —
a cold `.venv` has no bytecode cache yet, and Phoenix's first import
(pandas/sqlalchemy/pyarrow/scikit-learn) is noticeably slower than every
run after. Every subsequent run is warm and comes up in a few seconds.
Don't Ctrl+C it during this wait thinking it's hung — watch for either
`✓ MCP servers + Phoenix are up.` or an explicit `✗` error line.

**Check it worked:** you should see this line and the terminal should
stay open (it's running in the foreground):

```
→ Starting Chronicle API + UI on :8000 (Ctrl+C to stop everything)...
```

Now open **http://localhost:8000** in your actual browser for the UI,
and **http://localhost:6006** for the Phoenix trace viewer. Then go do
§7 below.

#### 6b. Docker Compose

```bash
docker compose build
docker compose up -d
```

This starts three containers:

| Service | Image | Port | Notes |
|---|---|---|---|
| `phoenix` | `arizephoenix/phoenix:latest` | 6006 (UI/OTLP-http), 4317 (OTLP-grpc) | `api` waits on its healthcheck before starting |
| `api` | built from `Dockerfile` | 8000 | The FastAPI gateway + LangGraph swarm |
| `ui` | `nginx:alpine` | 8080 | Serves `index.html` standalone (same page `api` also serves at `/`) |

The compose project is explicitly named `chronicle-session14-3` (see the
`name:` line at the top of `docker-compose.yml`) — this repo shares its
directory basename (`chronicle`) with every other session folder in this
course, so an unnamed project would collide with another session's
containers/networks the moment both had ever been started on the same
machine.

The `api` container reads `.env` via `env_file` and overrides
`PHOENIX_COLLECTOR_ENDPOINT` to `http://phoenix:6006/v1/traces` (service
name, not `localhost`, since it's on the compose network). The image
also bakes in `monitoring_daemon.py` and `fallback_cascade.py`, so you
can run their standalone verification suites *inside* the container too:

```bash
docker compose exec api python fallback_cascade.py
docker compose exec api python monitoring_daemon.py
```

**This does not run the 5 MCP servers as containers** — same as every
prior session in this repo. `MCPClientPool` inside the `api` container
will silently fall back to the built-in calibration dataset instead of
hitting live MCP data. `./run_dev.sh` (§6a) is the only path confirmed
working end-to-end with live MCP data. If you need both Docker and live
MCP, run the 5 servers separately (`bash mcp_servers/start_all.sh`) and
point `MCP_SOURCE_CONFIG` in `agent.py` at `host.docker.internal:<port>`
instead of `localhost:<port>`.

**Check it worked:**

```bash
docker compose ps
```

All three services (`phoenix`, `api`, `ui`) should say `Up` (phoenix
should say `Up ... (healthy)`). Then:

```bash
curl http://localhost:8000/health
```

should return JSON starting with `{"status":"ok","session":"14.2",...}`
— **`"14.2"` is correct, not a bug**; see Part I's "what's genuinely new"
note above for why the live-wired session number and the folder/README
session number differ on purpose. What matters here is that you get JSON
back at all, not a connection-refused error. If `api` isn't `Up`, run
`docker compose logs api` and read the last 20 lines before doing
anything else.

Now open **http://localhost:8000** (or **:8080**) in your browser, and
**http://localhost:6006** for Phoenix. Then go do §7 below.

Tear down when you're done:

```bash
docker compose down
```

### 7. UI verification checklist

Do this after §6, with the app open in an actual browser tab. Every item
below maps to a real element on the page — if something doesn't match,
that's your bug report.

**A. Page loads at all**
- [ ] http://localhost:8000 loads without a blank page or browser error
- [ ] Top-left shows the `Chronicle.` logo; top-right shows a session
      pill reading **Session 14.3** and "Fallback Cascade & Circuit
      Breaker — Course Complete"
- [ ] The session-progress strip near the top ends with `🏁 S14.3
      Fallback Cascade` as the final (active) step, with every step
      before it checked (✅) — there is no trailing `···`, this is the
      last one
- [ ] Left side: an "Analyst Chat" panel with a greeting message from
      "Chronicle" already in it

**B. Dashboard cards auto-populate (give it ~2 seconds after load)**

None of these need a click — they fetch on page load. If any of them
say `API offline — start python api.py`, the page can't reach the
backend: confirm the API is actually running (§6) and that you're not
blocked by a browser extension / ad-blocker on `localhost` requests.

- [ ] **Agent Status** — lists all 5 agents
- [ ] **VRAM Budget** — click FP16 / INT8 / INT4 / FP32 and confirm the
      numbers actually change between them
- [ ] **Tiered VRAM Budget** — rows filled with GB numbers
- [ ] **Monthly GPU Cost** — rows filled with `$` amounts
- [ ] **vLLM Deployment Config** — rows filled
- [ ] **OOM Safety Check** — rows filled, should read as safe
- [ ] **MCP Data Connectors** — 5 rows (spotify/finance/fitness/github/journal)
- [ ] **Gateway** — Session reads `14.2` (the live-wired capability
      tier — see Part I), Version, Uptime (ticking up), Graph =
      `compiled ✓`
- [ ] **Semantic Cache** — Hits/Misses/Hit Rate/USD saved show `0` (not
      `—`, that's fine on a fresh start — `—` stuck forever means the
      fetch failed)

**C. A real end-to-end analysis (the test that actually matters)**
- [ ] Click one of the "Try:" example chips (e.g. "🎵 Spotify · mood") —
      the input box fills with a real question
- [ ] Click **Send** — this streams via SSE under the hood
- [ ] **Live Event Timeline** fills in order: `stream_start` →
      5× `agent_handoff` (one per agent, in order: Ingestion, Pattern,
      Timeline, Brutality, Synthesis) → occasional `tool_call`/`tool_result` →
      `final_answer`
- [ ] **Agent Status** highlights each agent as it becomes active, in order
- [ ] **Inference Metrics** populates: Wall time, TTFT, Min/Max TTFT, Success
- [ ] A new message appears in the chat with actual brief text — not
      empty, not a raw error/stack trace
- [ ] This takes roughly 60–90 seconds for a real 5-agent run against
      live Gemini — that's normal, not a hang. If it's stuck past 3
      minutes with nothing new in the Live Event Timeline, something's
      actually wrong — check the terminal running the API for errors.

**D. The async path**
- [ ] Type a different question, click **Send Async** instead of Send
- [ ] An **Async Job Queue** card appears (it's hidden until first use)
      showing a Job ID, and status moving `queued` → `processing` →
      `completed`, with the active node updating and poll count rising
- [ ] Once `completed`, the result text appears in that card

**E. The semantic cache is actually caching**

Verified directly against a running instance of this session's build via
`curl` (not just read from code): `app.state.cache` in `api.py` is only
read/written around the `/analyze/async` job path — `/analyze/stream`
(the plain **Send** button, step C) always runs a fresh 5-agent pass,
by design, so it can stream live tokens. Re-sending an identical
question through **Send** will *not* hit the cache; through
**Send Async** it will. Use Send Async for this check:

- [ ] Click **Send Async** with a question, let it reach `completed`
      (step D)
- [ ] Click **Send Async** again with the *exact same* question text
- [ ] The second call returns effectively instantly — the Async Job
      Queue card should go straight to `completed` (a live check on this
      build showed `"status":"completed_from_cache"` with the job
      resolving in the same HTTP round-trip, not a queued→processing
      poll cycle)
- [ ] The **Semantic Cache** card's Hits counter increments and USD
      saved goes up from `0` (a live check on this build showed
      `served_hits: 1, misses: 1, served_hit_rate: 0.5` after one miss
      + one hit)
- [ ] The **Semantic Cache** card's Hits counter increments and USD saved
      goes up from `0`

**F. Tracing is wired up**
- [ ] Open http://localhost:6006 (Phoenix) in a new tab
- [ ] A project (default name: `default`) exists with spans from the
      requests you just made — look for span names like
      `chronicle.ingestion`, `chronicle.pattern`, `chronicle.brutality`,
      `chronicle.synthesis`, `llm.call`

**G. Direct API sanity check (optional — proves the UI isn't hiding a broken backend)**
```bash
curl http://localhost:8000/health        # "status":"ok", "session":"14.2"
curl http://localhost:8000/health/live   # {"status":"alive"}
curl http://localhost:8000/health/ready  # {"status":"ready","graph":true,"mcp":true}
```

**H. Session 14.3's own capability (not exercised through the browser — run it from a terminal)**
- [ ] `python fallback_cascade.py` (from §5) ends with `You now own the
      stack.` and shows exactly one `[FALLBACK → secondary]` marker in
      the Cut Cable transcript, with chunks from both `primary` and
      `secondary` around it
- [ ] `python monitoring_daemon.py` still completes its Session 13.3
      degradation demo unchanged (`✓ Session 13.3 COMPLETE.`) — the
      three new S14.3 tripwires are additive and stay silent here
      because the seeded fixtures don't carry `fallback_tier`/
      `circuit_state` yet

**If every box above is checked, the entire stack — swarm, router,
cache, tracing, monitoring, and the new cascade — is confirmed working
end-to-end.** If something fails partway through, note exactly which
lettered step it was and check §10 (Troubleshooting) — the section
headers there line up with the most common failure points.

---

## Part IV — Reference

### 8. API reference

| Method | Path | What it does |
|---|---|---|
| GET | `/` | Serves the UI (`index.html`) |
| GET | `/health` | Full status: agents, VRAM/cost model, cache stats, capabilities |
| GET | `/health/live` | Liveness probe |
| GET | `/health/ready` | Readiness probe (graph compiled, MCP pool built) |
| POST | `/analyze` | Synchronous — blocks until the full swarm finishes (~60–90s) |
| POST | `/analyze/stream` | SSE stream of agent handoffs, tool calls, and the final brief |
| POST | `/analyze/async` | 202 Accepted — returns immediately, poll for the result |
| GET | `/analyze/jobs/{job_id}` | Poll an async job's status/result |
| GET | `/vram-budget`, `/vram-budget/tiered`, `/cost-model`, `/survivability`, `/calibration-stats`, `/deployment-config`, `/oom-check`, `/concurrency-table` | Infrastructure-planning endpoints from earlier sessions (VRAM sizing, GPU cost projections, quantization survivability) |

Example:

```bash
curl -X POST http://localhost:8000/analyze \
  -H 'Content-Type: application/json' \
  -d '{"question": "What does my data say about my work-life balance?", "data_sources": ["spotify","github","journal"]}'
```

`fallback_cascade.py` has no HTTP endpoints of its own in this session —
it's exercised entirely through its own `__main__` block (§5/§7H), not
through `api.py`.

### 9. Master project verification checklist

This is the one checklist to run through if someone asks "does the whole
14-week project actually work end to end, right now, on this clone."
Go top to bottom; every item cites the section that explains it if it
fails.

**Environment**
- [ ] `python3 --version` ≥ 3.11 (§1)
- [ ] `pwd` ends in `.../chronicle` before running any command below (§3)
- [ ] `.env` contains a real key starting with `AIza`, no quotes (§4)

**Every standalone module verifies clean (§5)**
- [ ] `python semantic_cache.py` → 6/6
- [ ] `python judge_pipeline.py` → completes, prints a judged score
- [ ] `python model_router.py` → 8/8
- [ ] `python monitoring_daemon.py` → completes, `✓ Session 13.3 COMPLETE.`
- [ ] `python fallback_cascade.py` → 7/7, ends with `You now own the stack.`
- [ ] `python agent.py` → 18/18

**The full app boots (§6)**
- [ ] `./run_dev.sh` (or `docker compose up -d`) comes up with no
      unhandled tracebacks in the terminal/`docker compose logs api`
- [ ] `curl http://localhost:8000/health` returns `"status":"ok"`
- [ ] `curl http://localhost:8000/health/ready` returns
      `"graph":true,"mcp":true`

**The UI actually works (§7)** — sections A through H all checked

**Nothing regressed between sessions**
- [ ] The Session 13.3 monitoring demo still ends in
      `✓ Session 13.3 COMPLETE.` after the S14.3 tripwire additions
      (proves the new tripwires are additive, not breaking)
- [ ] The Session 14.2 model-router demo (`python model_router.py`)
      still shows `AGENT_TIER_MAP` routing brutality/synthesis to
      `frontier-model` and everything else to `utility-model`
- [ ] The semantic cache's hit-rate SLO (`served_hit_rate`) still shows
      up in `monitoring_daemon.py`'s printed `SLO REGISTER`

**If every box in this section is checked, this is a verified,
reproducible, end-to-end clone of the complete 14-week Chronicle
build.**

### 10. Troubleshooting

Match the exact error text below, top to bottom — most issues are one
of these.

- **`GEMINI_API_KEY environment variable is not set`** — `.env` exists
  but wasn't loaded into your current shell. Either use `run_dev.sh`
  (loads it for you), or run `export $(grep -v '^#' .env | xargs)`
  yourself before the command that failed. Opening a *new* terminal tab
  resets this — you have to re-export there too.
- **`your_actual_key_here` shows up anywhere in an error** — you copied
  `.env.example` to `.env` but never actually edited `.env` (or edited
  the wrong file). Go back to §4.
- **401 / "API key not valid" from Google** — the key was pasted with
  quotes, extra whitespace, or is simply wrong/revoked. Re-copy it fresh
  from [aistudio.google.com](https://aistudio.google.com), no quotes.
- **`404 ... no longer available to new users` mentioning
  `gemini-2.5-pro`** — see the model-choice note in §4. This repo's
  frontier tier already points at `gemini-pro-latest` to route around
  it; if you see this error anyway you've likely pinned an older model
  name yourself somewhere.
- **Empty `honest_analysis`/`final_brief` with no exception raised** — the
  concrete Gemini model behind a logical tier in `model_router.py`
  returned a non-2xx response; the shim swallows the error body into an
  empty string. Check the model name is current (§4 note above).
- **`fallback_cascade.py`'s Cut Cable drill shows `✗ No secondary tier
  chunks`** — before this session, this could happen because of a real
  dict-key collision bug (two tiers sharing one model name silently
  merged their bookkeeping); it's fixed as of this session (see Part I,
  "A bug this session found and fixed"). If you still see it on a fresh
  clone, you're likely running an older copy of `fallback_cascade.py` —
  confirm `TIER_ORDER` (not a `TIER_LABELS`-keyed-by-model-string
  pattern) is what drives `FallbackRouter`'s counters.
- **`CERTIFICATE_VERIFY_FAILED` on macOS** — already handled: every
  outbound Gemini call in this repo builds its `aiohttp` session with an
  explicit `ssl.create_default_context(cafile=certifi.where())` context
  rather than relying on the system default. If you still hit this,
  you're likely running code outside this repo's pattern.
- **`Permission denied` running `./run_dev.sh`** — `chmod +x run_dev.sh`
  once, then re-run.
- **`Cannot connect to the Docker daemon`** — Docker Desktop isn't
  actually running, just installed. Open it and wait for the whale icon
  to show "running" before retrying `docker compose` commands.
- **Port already in use** — `run_dev.sh` skips any of 3001–3005/6006/8000
  it finds already bound (safe to re-run); Docker Compose will fail
  outright if 6006, 8000, or 8080 are taken on the host. Find and stop
  whatever's holding the port (`lsof -i:8000` on macOS/Linux), or don't
  run §6a and §6b at the same time (see §0, mistake #5) — they both want
  the same ports. Note that other session folders in this course also
  default to ports 8000/6006 — if another session's stack (local or
  Docker) is still up, stop it first.
- **`✗ Port 6006 never came up`** on the very first `run_dev.sh` run —
  cold-start timing, not a real failure; see the note at the end of §6a.
  Just re-run `./run_dev.sh` — the second run is warm and comes up fast.
- **UI shows "API offline — start python api.py" on every dashboard card** —
  the page loaded but can't reach the backend. Confirm the API is
  actually running and listening on port 8000 (`curl http://localhost:8000/health`
  from a terminal), and that you're viewing the page at `http://` not
  `https://`.
- **Docker `api` container can't reach live MCP data** — expected; see
  the note in §6b. Fallback to the calibration dataset is silent and by
  design (`sources_live` in the `/analyze` response tells you which).
- **`/health`'s `"session"` field says `"14.2"` even though this is the
  Session 14.3 folder** — not a bug, see Part I's "what's genuinely new"
  note. It reflects the last capability actually wired into the live
  request path (the model router), not the folder/README version.
- **`FutureWarning: All support for the google.generativeai package has
  ended`** — cosmetic. Google deprecated this SDK in favor of
  `google-genai`; every script in this repo still works correctly on the
  deprecated package, this warning does not fail any check or block any
  functionality. Safe to ignore for the purposes of this course.