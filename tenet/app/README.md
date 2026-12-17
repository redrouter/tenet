# Local web backend

`tenet.app.server.create_app(runs_dir="runs", token=None, workers=1, workspace_dir=...)` creates
an ASGI app. Run it with `uvicorn tenet.app.server:create_app --factory`;
uvicorn defaults to `127.0.0.1` (also exposed as `server.HOST`). Programmatic
callers can supply a persistent runs directory and optional bearer token.
Supply `workspace_dir` explicitly to enable workspace routes; omitting it leaves
them at HTTP 503. An explicit `None`, used by the CLI when `--workspace` is absent,
selects `TENET_WORKSPACE_DIR`, then `TENET_RUNS_DIR/workspace`, then `./workspace`. Creating the app and reading metadata do not create workspace
directories. `tenet.app.workspace.create_app` is a compatibility alias for this
same factory.

Uploads accept raw bytes with `filename`/`name` query parameters, or exactly one
multipart `file` field. The complete request is capped even without
Content-Length and spooled to temporary disk storage. Multipart parsing uses
bounded chunks and preserves binary bytes; validation and saving run in worker
threads. Format validation currently requires materializing the capped artifact
in a worker. Temporary upload files are closed on success and failure.

Steering files live under `/api/files`: `GET /api/files` lists the workspace's
files, `POST /api/files/upload` adds one, `GET /api/files/{name}` returns its
manifest and audit and `GET /api/files/{name}/download` returns its bytes.
`POST /api/files/import-registered` with JSON `{"name": "<alias>"}` copies a file
the mounted model server serves (a `files[].name` from `GET /api/inference`)
into the workspace, so a variant tried in the Workbench can be evaluated and
exported. The alias is only a key into the serve registry; the source is the
registry entry's own path and the target keeps that file's filename. The
workspace is checked first, so a copy made earlier stays the answer after the
served file is rebuilt or removed. Otherwise the source must still be a plain
file inside the registered directory; its bytes are read up to the format cap,
validated as an upload is, compared with the behavior and content digests the
registry admitted, and saved through the same exclusive write as an upload.
Responses:

- `200 {"imported": true, "file": {...}}`, where `file` has the shape of one
  `GET /api/files` entry.
- `200 {"imported": false, "file": {...}}` when the workspace already holds that
  filename with the same behavior digest, including when the app serves the
  workspace's own files directory.
- `404` when chat is off or the alias is not registered.
- `409` with detail code `workspace_name_conflict` when the workspace holds a
  different file, an unreadable file or a symlink under that filename; nothing
  is overwritten or written through.
- `409` with detail code `registered_file_changed` when the served file on disk
  is missing, unreadable, a symlink, outside the registered directory, over the
  cap, invalid, or has a different behavior or content digest from the one
  admitted.
- `422` with detail code `profile_not_importable` for a profile alias.
- `422` with detail code `name_not_importable` when the served file's filename
  is not a valid workspace filename (for example it contains `..` or is longer
  than 200 characters).
- `422` for a body that is not a JSON object with a string `name`, `413` above
  4 KiB.
- `503` (`workspace not configured`) when the app was created without a
  workspace.

Error bodies never echo request text or server paths.

Each valid `GET /api/concepts` entry has a read-only `data_status`: `ready` (inline or
bundled examples, or an open registered set fetched when a build runs), `needs_setup` (a
gated set: accept its terms and set a token first), `unregistered` (the named set is in no
registry, so a build always fails) or `unresolvable` (the set has no pin or no verifiable
categories, so a build always fails). It comes from registry metadata only. The route never
looks in the sealed store, so `needs_setup` does not say whether the setup has been done.

The Workbench and `/v1` share one model. `GET /api/engine` returns
`{state, model, device, revision, error, progress, started, models, devices}`.
States are `off`, `downloading`, `loading`, `ready`, `unloading` and `error`.
Progress is null or `{phase: "download"|"load", done_bytes, total_bytes, message}`.
The catalog uses the pinned runtime file list for download and weight sizes,
so both are available offline, even before download. Devices match `GET /api/devices`.

`POST /api/engine/load` takes `model`, optional `device` (default `auto`) and
`confirm_download` (default false). It returns 202 for a background load or 422
for an invalid model or device. Switching models and `POST /api/engine/unload`
let admitted requests finish before freeing the model. New `/v1` requests get
503 until a model is ready. Conflicting engine changes return 409.
`POST /api/engine/reload-files` revalidates all workspace files and profiles,
drops removed or invalid entries, clears compiled stacks and returns the
`GET /api/inference` payload. It returns 409 without a model or with fixed `--files`.

Engine loads, `POST /api/jobs` and `POST /api/jobs/{id}/requeue` return 409 with
`{"detail": {"code": "download_required", "model", "repo", "revision", "download_bytes"}}`
for an uncached base. Retry with `"confirm_download": true` in the JSON body.
Jobs check the last `--model` before `--`, including on retry. Endpoint model IDs
need no download. For `quant-parity`, prepare and reference use the CLI default
when the model is omitted. Ingest checks tokenizer files only. Measure checks
the replacement checkpoint and asks even if its size is unknown. Skip and
report use no model.

Cache-only bases return `model_not_downloaded` even if confirmed. Once the
evaluation base is cached, a preset run checks the selected judges. A single
`download_required` response lists missing judges in `detail.judges` with
`role`, `model`, `repo`, `revision` and `download_bytes` for each. The top-level
`detail.download_bytes` sums the remaining bytes. The check uses local file
sizes for pinned revisions and runs again on requeue. Confirmation covers
all listed judges. Diagnostics and offline reports need no judges.

Host headers default to localhost, 127.0.0.1 and [::1]; use `allowed_hosts`
to allow other names when serving elsewhere. State-changing API requests reject
foreign Origins and `Sec-Fetch-Site: cross-site`. Empty tokens are rejected.
The token protects all `/api` requests, including health and SSE; a frontend
using a token must use a streaming fetch that sends the Authorization header.
`web/dist`, when present in the checkout, supplies assets and SPA navigation.

Each non-private module in `routes/` exposes `router` and is discovered at app
creation. The job queue defaults to one worker; `workers` allows the user
to choose a different concurrency limit. An exclusive directory lock prevents
two app instances from claiming the same queue.

Jobs execute the `tenet` executable from the server interpreter's scripts
directory directly, without a shell or a PATH lookup.
The submitted argv starts with a command name; the backend adds `--json` if
absent and records that final argv and its copyable shell representation.
Command names are discovered once at startup and cached, from argparse's
positional choices or Click's plain Commands help section. Unsupported CLI help formats raise an explicit
service error.

Each job directory contains `job.json`, `stdout.json`, `stderr.log` and
`events.jsonl`. State changes are saved with atomic replacement. Queued jobs
resume at startup; recorded process groups are stopped before workers start,
and formerly running jobs become interrupted. `pgid` in job.json tracks the
active process group and is cleared after cleanup. Requeue repeats
the recorded invocation under the same id, resets progress and timestamps,
and overwrites stdout/stderr. `attempt` starts at 1 and increments on requeue;
events.jsonl always describes the current attempt. Earlier events are archived
as events.<attempt>.jsonl, so SSE never replays a previous attempt's terminal
state. Reconnect event numbers reset on requeue. Cancelled queue entries cannot
claim the position of a later attempt. Command-specific
checkpoint flags must be included in argv; the backend does not implement
checkpointing. Failed, interrupted and cancelled jobs can be requeued.
Cancellation sends SIGINT to the subprocess group, then SIGKILL after a
two-second grace period, including descendants whose leader already exited.
The worker bounds stderr draining after group cleanup. Shutdown stops active
subprocesses and marks their jobs interrupted, leaving queued work for the
next server.

Commands may call `tenet.app.progress.emit(step, total, message)`. This is a
no-op unless `TENET_JOB_ID` is set by the job worker. Inside a job it emits
`tenet-progress:` followed by one JSON object and a newline on stderr. Counts
and messages must describe actual work. Other stderr lines become log events.
SSE replays persisted events, then follows new events until the job terminates;
`Last-Event-ID` is a one-based event number for reconnects. Result returns the
command's JSON envelope, or HTTP 409 when none is available.
