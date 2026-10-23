# Campaign Records and Recovery

## Pause, recovery, and failures

### Live replay record containers

New replay preparations write directly to one SQLite namespace per seed during
execution. Configure durable local `TRICYCLE_RECORDS_ROOT`; never use a remote
mount for live WAL writes. Read logical records through campaign interfaces or
`replay.runtime_records read/list/verify`. State and its transition journal are
logical keys, not ordinary files. External handoffs are temporary local files
whose locations are recorded for recovery.

Follow [live replay records](../../../../docs/compact-replay-records.md) for consistent
snapshots, explicit migration, and `recover-agent`. Migration requires paused
supervisors and readers, exact-byte preservation, and an audited storage-only
source amendment when bindings change. Preserve original failure records and
scientific bindings. New agents use the same English instructions and numerical
validation. Interrupted output imports never authorize duplicate model calls or
remote submissions. Native containers need no completion-time consolidation;
`record_store watch` finalization only verifies them. Historical sealed records
retain their explicit restore path. These interfaces do not replace the QM CLI.

```bash
uv run --package tricycle-agent tricycle-agent campaign pause --run-dir /absolute/campaign
uv run --package tricycle-agent tricycle-agent campaign resume --run-dir /absolute/campaign
uv run --package tricycle-agent tricycle-agent campaign watch --run-dir /absolute/campaign --live --allow-submit
```

Pause takes effect after the current operation and does not terminate remote jobs. Resume clears pause/error counters without directly performing external actions. Status/download errors use backoff and become blocked at max_failures; repair the cause before resuming.

Original Bohr download reports live at `downloads/download-results.tsv`. The orchestrator atomically copies them to batch root for acquisition validation and records source path/hash in round `download-source.toml`. Agents write responses to temporary files then rename, preventing partial TOML reads.

After interrupted agent commands, inspect `agent-process.toml`, logs, and artifacts to establish process state and recover responses. If restart is necessary, confirm the old process stopped, explicitly remove that stage's `agent-invocation.toml`, then resume. Do not delete accepted responses or frozen selection requests to redo decisions.

Submission errors/process exits preserve `state.inflight`. Check Bohr and each worker `submit.out`, then complete truthful `submit-results.tsv`. Monitoring begins automatically only when all planned workers have receipts. Never clear inflight or resubmit when submission outcome is uncertain. For genuinely missing partial-batch submissions, complete remote reconciliation first and use the existing Bohr recovery flow; supervision never guesses remote IDs.

Replay submission timeouts retain the round's `submission-inflight.json` and automatically reconcile through the Bohr adapter. Reuse an exact remote match; permit resubmission only after two complete absence checks at least 60 seconds apart, with at most three restarts per round. Incomplete or ambiguous remote listings cannot prove absence. Preserve `submission-reconciliation/` and `submission-timeouts/`. Agent invocation timeouts use separate proposal/review restart counters (three restarts each) and retain failed calls under `decision/timeout-attempts/`; they do not consume scientific correction attempts. A timed-out review restarts from its validated proposal. Exhaustion retains evidence for explicitly authorized recovery.

After budget exhaustion, monitor/download the last submitted batch before marking complete, without another acquisition call. Audit with `history/*.toml`, round tasks/responses/evidence, selection traces, and results.
