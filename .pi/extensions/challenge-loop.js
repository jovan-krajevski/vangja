/**
 * Vangja challenge-loop Pi extension.
 *
 * Registers the /loop/dev/challenge/... command family described in
 * 02-challenge-loop-guide.md.  The extension never creates a git commit,
 * pushes, tags, or amends git history; all state and artifacts live under
 * loop/dev/challenge/.
 */

import fs from "node:fs";
import path from "node:path";

const DATASET_IDS = [
  "D-AIR",
  "D-PEYTON",
  "D-MULTISTORE",
  "D-TIMESEERS",
  "D-RADTKE",
  "D-SMARTHOME",
  "D-STOCKS",
];

const MODEL_CASE_IDS = [
  "M1-AIR-ADD",
  "M1-AIR-MULT",
  "M1-AIR-INFER",
  "M1-PEYTON",
  "M1-MULTI-SEQ",
  "M1-MULTI-SIM",
  "M1-CAVEAT",
  "M2-INDIVIDUAL",
  "M2-PARTIAL",
  "M2-UNIFORM",
  "M2-NORMAL",
  "M2-BETA",
  "M2-TREND",
  "M2-RADTKE-HIER",
  "M3-RADTKE",
  "M3-SMARTHOME",
  "M3-STOCKS",
  "M3-SYNTHETIC",
  "M4-RADTKE",
  "M4-SMARTHOME",
  "M4-STOCKS",
  "M4-SYNTHETIC",
];

const REQUEST_EVENT = "prompt-template:subagent:request";
const RESPONSE_EVENT = "prompt-template:subagent:response";

function cliPath(cwd) {
  return path.join(cwd, "loop", "dev", "challenge", "cli.py");
}

function challengeDir(cwd) {
  return path.join(cwd, "loop", "dev", "challenge");
}

function trimForNotify(text, max = 3500) {
  const value = String(text ?? "").trim();
  if (value.length <= max) return value;
  return value.slice(0, max) + `\n… [truncated ${value.length - max} chars]`;
}

function parseJsonLoose(text) {
  try {
    return JSON.parse(String(text).trim());
  } catch {
    return null;
  }
}

async function runCli(pi, cwd, args, options = {}) {
  const timeout = options.timeout;
  const execOptions = { cwd, maxBuffer: 64 * 1024 * 1024 };
  if (timeout !== undefined) execOptions.timeout = timeout;
  return await pi.exec("uv", ["run", "python", cliPath(cwd), ...args], execOptions);
}

async function runCliAndNotify(pi, ctx, args, title) {
  ctx.ui?.setStatus?.("challenge-loop", `Running ${title}...`);
  try {
    const result = await runCli(pi, ctx.cwd, args);
    const ok = result.code === 0;
    const combined = [result.stdout?.trim(), result.stderr?.trim()].filter(Boolean).join("\n");
    ctx.ui?.notify?.(`${title}: ${ok ? "ok" : `exit ${result.code}`}\n${trimForNotify(combined)}`, ok ? "info" : "error");
    try {
      pi.appendEntry?.("challenge-loop", {
        command: title,
        args,
        exitCode: result.code,
        stdoutPreview: String(result.stdout ?? "").slice(-4000),
        stderrPreview: String(result.stderr ?? "").slice(-4000),
        noGitCommitOrPush: true,
      });
    } catch {}
    return result;
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    ctx.ui?.notify?.(`${title} failed to start: ${message}`, "error");
    return { code: 2, stdout: "", stderr: message };
  } finally {
    ctx.ui?.setStatus?.("challenge-loop", undefined);
  }
}

function makeRequestId() {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
  return `req-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

function orchestratorAvailable(pi) {
  try {
    const tools = pi.getAllTools?.() ?? [];
    return tools.some((tool) => tool.name === "subagent");
  } catch {
    return false;
  }
}

async function runAllViaOrchestratorSubagent(pi, args, ctx) {
  const lockPath = path.join(challengeDir(ctx.cwd), ".orchestrator.lock");
  fs.mkdirSync(path.dirname(lockPath), { recursive: true });
  let lockFd;
  try {
    lockFd = fs.openSync(lockPath, "wx");
    fs.writeFileSync(
      lockFd,
      JSON.stringify(
        {
          pid: process.pid,
          startedAt: new Date().toISOString(),
          command: "run_all",
          note: "single active orchestrator lock",
        },
        null,
        2,
      ),
    );
  } catch {
    ctx.ui?.notify?.(
      "A challenge-loop run_all orchestrator is already active (lock: loop/dev/challenge/.orchestrator.lock). Wait for it to finish before starting another.",
      "error",
    );
    return;
  }

  try {
    const stateResult = await runCli(pi, ctx.cwd, ["state", "--json"], { timeout: 60_000 });
    const top = parseJsonLoose(stateResult.stdout) ?? {};
    let runId;
    if (args.includes("--fresh")) {
      runId = `challenge-${new Date().toISOString().replace(/[-:.]/g, "").slice(0, 15)}Z-${process.pid}`;
    } else if (
      top.run_id &&
      top.mode === "run_all" &&
      !["completed", "completed_with_blocked", "failed_preflight"].includes(top.status)
    ) {
      runId = top.run_id;
    } else if (top.run_id && top.mode === "run_all" && !args.includes("--fresh")) {
      // Completed run_all: resume returns the existing terminal state/report idempotently.
      runId = top.run_id;
    } else {
      runId = `challenge-${new Date().toISOString().replace(/[-:.]/g, "").slice(0, 15)}Z-${process.pid}`;
    }
    const hasRunIdArg = args.some((arg) => arg === "--run-id" || arg.startsWith("--run-id="));
    const cliArgs = ["run-all", "--json", ...(hasRunIdArg ? [] : ["--run-id", runId]), ...args];
    // Avoid duplicate --fresh passing through to CLI (CLI accepts --fresh).
    const task = [
      "You are the single bounded-context orchestrator for the Vangja challenge loop run_all job.",
      "Follow loop/dev/challenge/orchestrator_instructions.md exactly.",
      "Do not ask questions, do not edit source files yourself, and NEVER run git commit, git push, git tag, or git amend.",
      "Execute this command from the repository root using bash, wait for completion, and return ONLY its final compact JSON receipt (or a concise failure receipt):",
      "",
      `uv run python loop/dev/challenge/cli.py ${cliArgs.map((a) => JSON.stringify(a)).join(" ")}`,
      "",
      "Do not read full logs, notebooks, or full transcripts. Return only status, run_id, report_path, summary_path, pending_manual_commands, findings count, and changed_files count.",
    ].join("\n");

    if (!orchestratorAvailable(pi)) {
      // Environment without the subagents extension: perform the deterministic
      // serial job directly rather than hanging or asking the user.
      const fallback = await runCli(pi, ctx.cwd, cliArgs);
      ctx.ui?.notify?.(trimForNotify(fallback.stdout || fallback.stderr || "run_all finished"), fallback.code === 0 ? "info" : "error");
      return fallback;
    }

    const requestId = makeRequestId();
    const ownerRunId = runId;
    const nodeId = "challenge-orchestrator";
    const response = await new Promise((resolve, reject) => {
      const timeoutMs = 24 * 60 * 60 * 1000;
      let timer = setTimeout(() => {
        unsubscribe?.();
        reject(new Error("orchestrator subagent response timed out"));
      }, timeoutMs);
      const unsubscribe = pi.events.on(RESPONSE_EVENT, (payload) => {
        if (!payload || payload.requestId !== requestId) return;
        if (payload.ownerRunId !== ownerRunId || payload.nodeId !== nodeId) return;
        clearTimeout(timer);
        unsubscribe?.();
        resolve(payload);
      });
      ctx.ui?.setStatus?.("challenge-loop", `run_all orchestrator ${runId} running...`);
      pi.events.emit(REQUEST_EVENT, {
        requestId,
        ownerRunId,
        nodeId,
        agent: "worker",
        task,
        context: "fresh",
        cwd: ctx.cwd,
        timeoutMs,
        result: { kind: "text" },
      });
    });
    ctx.ui?.setStatus?.("challenge-loop", undefined);
    const status = response.status ?? "unknown";
    const result = response.result;
    const resultText =
      typeof result === "string"
        ? result
        : result && result.kind === "text" && typeof result.text === "string"
          ? result.text
          : result && result.kind === "structured"
            ? JSON.stringify(result.value)
            : JSON.stringify(result ?? response);
    ctx.ui?.notify?.(
      `run_all orchestrator ${runId}: ${status}\n${trimForNotify(resultText)}`,
      status === "completed" ? "info" : "error",
    );
    try {
      pi.appendEntry?.("challenge-loop", {
        command: "run_all",
        runId,
        orchestratorStatus: status,
        resultPreview: String(resultText).slice(-4000),
        noGitCommitOrPush: true,
      });
    } catch {}
    return { code: status === "completed" ? 0 : 1, stdout: resultText, stderr: "" };
  } catch (error) {
    ctx.ui?.setStatus?.("challenge-loop", undefined);
    const message = error instanceof Error ? error.message : String(error);
    ctx.ui?.notify?.(`run_all orchestrator failed: ${message}`, "error");
    return { code: 2, stdout: "", stderr: message };
  } finally {
    try {
      if (lockFd !== undefined) fs.closeSync(lockFd);
    } catch {}
    try {
      fs.unlinkSync(lockPath);
    } catch {}
  }
}

async function getSpecCompletions(pi, cwd, prefix) {
  try {
    const result = await runCli(pi, cwd, ["list", "--json"], { timeout: 30_000 });
    const specs = parseJsonLoose(result.stdout);
    if (!Array.isArray(specs)) return null;
    const items = specs
      .map((spec) => String(spec.spec_id ?? ""))
      .filter((value) => value.startsWith(prefix.trim()))
      .map((value) => ({ value, label: value }));
    return items.length ? items : null;
  } catch {
    return null;
  }
}

function simpleCompletions(values) {
  return (prefix) => {
    const p = String(prefix ?? "").trim();
    const matches = values.filter((value) => value.startsWith(p));
    return matches.length ? matches.map((value) => ({ value, label: value })) : null;
  };
}

export default function challengeLoopExtension(pi) {
  const commands = [
    {
      name: "loop/dev/challenge/list",
      description: "List challenge specs, statuses and validation findings",
      handler: async (args, ctx) => {
        const parts = String(args ?? "").trim().split(/\s+/).filter(Boolean);
        await runCliAndNotify(pi, ctx, ["list", ...parts], "/loop/dev/challenge/list");
      },
      getArgumentCompletions: simpleCompletions(["matrices", "core", "components", "datasets", "models"]),
    },
    {
      name: "loop/dev/challenge/show",
      description: "Show one normative challenge spec and latest challenge-log entries",
      handler: async (args, ctx) => {
        const parts = String(args ?? "").trim().split(/\s+/).filter(Boolean);
        if (!parts.length) {
          ctx.ui?.notify?.("Usage: /loop/dev/challenge/show <spec-id>", "warning");
          return;
        }
        await runCliAndNotify(pi, ctx, ["show", ...parts], "/loop/dev/challenge/show");
      },
      getArgumentCompletions: (prefix) => getSpecCompletions(pi, process.cwd(), prefix),
    },
    {
      name: "loop/dev/challenge/run",
      description: "Run selected probe(s) for one spec and write a run manifest/results",
      handler: async (args, ctx) => {
        const parts = String(args ?? "").trim().split(/\s+/).filter(Boolean);
        if (!parts.length) {
          ctx.ui?.notify?.("Usage: /loop/dev/challenge/run <spec-id> [probe-id]", "warning");
          return;
        }
        await runCliAndNotify(pi, ctx, ["run", ...parts], "/loop/dev/challenge/run");
      },
      getArgumentCompletions: (prefix) => getSpecCompletions(pi, process.cwd(), prefix),
    },
    {
      name: "loop/dev/challenge/run_all",
      description: "Autonomous serial package/spec challenge run; never runs dataset/model benchmarks or git commit/push",
      handler: async (args, ctx) => {
        const parts = String(args ?? "").trim().split(/\s+/).filter(Boolean);
        await runAllViaOrchestratorSubagent(pi, parts, ctx);
      },
      getArgumentCompletions: simpleCompletions(["--fresh", "--json"]),
    },
    {
      name: "loop/dev/challenge/dataset",
      description: "Manually start one dataset fixture step (single dataset only; never batches models; never commits or pushes)",
      handler: async (args, ctx) => {
        const parts = String(args ?? "").trim().split(/\s+/).filter(Boolean);
        if (!parts.length) {
          ctx.ui?.notify?.(`Usage: /loop/dev/challenge/dataset <dataset-id> [probe-id]\nDatasets: ${DATASET_IDS.join(", ")}`, "warning");
          return;
        }
        await runCliAndNotify(pi, ctx, ["dataset", ...parts], "/loop/dev/challenge/dataset");
      },
      getArgumentCompletions: simpleCompletions(DATASET_IDS),
    },
    {
      name: "loop/dev/challenge/model",
      description: "Manually start one model case (fast single-split default; --full for notebook-scale; never commits or pushes)",
      handler: async (args, ctx) => {
        const parts = String(args ?? "").trim().split(/\s+/).filter(Boolean);
        if (!parts.length) {
          ctx.ui?.notify?.(`Usage: /loop/dev/challenge/model <case-id> [--full]\nCases: ${MODEL_CASE_IDS.join(", ")}`, "warning");
          return;
        }
        await runCliAndNotify(pi, ctx, ["model", ...parts], "/loop/dev/challenge/model");
      },
      getArgumentCompletions: (prefix) => {
        const p = String(prefix ?? "").trim();
        if (p.startsWith("--")) return simpleCompletions(["--full", "--json"])(p);
        return simpleCompletions(MODEL_CASE_IDS)(p);
      },
    },
    {
      name: "loop/dev/challenge/record",
      description: "Append an approved challenge-log entry and update spec status/revision",
      handler: async (args, ctx) => {
        const parts = String(args ?? "").trim().split(/\s+/).filter(Boolean);
        if (!parts.length) {
          ctx.ui?.notify?.("Usage: /loop/dev/challenge/record <spec-id> [--decision ...] [--observed ...] [--status ...]", "warning");
          return;
        }
        await runCliAndNotify(pi, ctx, ["record", ...parts], "/loop/dev/challenge/record");
      },
      getArgumentCompletions: (prefix) => getSpecCompletions(pi, process.cwd(), prefix),
    },
    {
      name: "loop/dev/challenge/check",
      description: "Re-run one spec's regression gates and relevant tests without changing specs",
      handler: async (args, ctx) => {
        const parts = String(args ?? "").trim().split(/\s+/).filter(Boolean);
        if (!parts.length) {
          ctx.ui?.notify?.("Usage: /loop/dev/challenge/check <spec-id> [probe-id]", "warning");
          return;
        }
        await runCliAndNotify(pi, ctx, ["check", ...parts], "/loop/dev/challenge/check");
      },
      getArgumentCompletions: (prefix) => getSpecCompletions(pi, process.cwd(), prefix),
    },
    {
      name: "loop/dev/challenge/report",
      description: "Generate a human-readable challenge status report",
      handler: async (args, ctx) => {
        const parts = String(args ?? "").trim().split(/\s+/).filter(Boolean);
        await runCliAndNotify(pi, ctx, ["report", ...parts], "/loop/dev/challenge/report");
      },
      getArgumentCompletions: simpleCompletions(["matrices", "core", "components", "datasets", "models"]),
    },
  ];

  for (const command of commands) {
    pi.registerCommand(command.name, {
      description: command.description,
      ...(command.getArgumentCompletions ? { getArgumentCompletions: command.getArgumentCompletions } : {}),
      handler: command.handler,
    });
  }
}
