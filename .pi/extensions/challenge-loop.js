/**
 * Vangja challenge-loop Pi extension.
 *
 * Registers the /loop/dev/challenge/... command family described in
 * loop/02-challenge-loop-guide.md.  The extension orchestrates the autonomous
 * development campaign and dispatches at most one serial worker/analyst
 * subagent at a time through the Pi subagents extension event bridge.
 * It never creates a git commit, pushes, tags, or amends git history.
 * NEVER run git commit, git push, git tag, or git amend from this extension.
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
const MAX_SUBAGENT_TIMEOUT_MS = 2_147_483_647;
const MAX_CLI_TIMEOUT_MS = 2_000_000_000;

let nodeCounter = 0;
let campaignLoopActive = false;

function processAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return error?.code === "EPERM";
  }
}

function isTransientSubagentFailure(status, errorText) {
  const state = String(status ?? "").toLowerCase();
  if (["paused", "cancelled", "stopped"].includes(state)) return true;
  const text = `${state} ${String(errorText ?? "")}`.toLowerCase();
  return /(rate[ -]?limit|429|quota|resource[ -]?exhausted|overloaded|provider|temporar|unavailable|capacity|timeout|timed out|connection|network|econn|socket|stream|detached for intercom|interrupt|aborted|cancelled|try again|retry later|service unavailable|bad gateway|gateway timeout|upstream)/i.test(
    text,
  );
}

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
  const raw = String(text ?? "").trim();
  if (!raw) return null;
  try {
    return JSON.parse(raw);
  } catch {}
  const start = raw.indexOf("{");
  const end = raw.lastIndexOf("}");
  if (start !== -1 && end > start) {
    try {
      return JSON.parse(raw.slice(start, end + 1));
    } catch {}
  }
  return null;
}

async function runCli(pi, cwd, args, options = {}) {
  const timeout = options.timeout;
  const execOptions = { cwd, maxBuffer: 128 * 1024 * 1024 };
  if (timeout !== undefined) execOptions.timeout = timeout;
  return await pi.exec("uv", ["run", "python", cliPath(cwd), ...args], execOptions);
}

async function runCliAndNotify(pi, ctx, args, title) {
  ctx.ui?.setStatus?.("challenge-loop", `Running ${title}...`);
  try {
    const result = await runCli(pi, ctx.cwd, args);
    const ok = result.code === 0;
    const combined = [result.stdout?.trim(), result.stderr?.trim()].filter(Boolean).join("\n");
    ctx.ui?.notify?.(
      `${title}: ${ok ? "ok" : `exit ${result.code}`}\n${trimForNotify(combined)}`,
      ok ? "info" : "error",
    );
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

function extractDelegationText(response) {
  const result = response?.result;
  if (typeof result === "string") return result;
  if (result && result.kind === "text" && typeof result.text === "string") return result.text;
  if (result && result.kind === "structured") return JSON.stringify(result.value);
  return JSON.stringify(result ?? response ?? {});
}

async function delegateSerialSubagent(pi, ctx, options) {
  const {
    ownerRunId,
    experimentId,
    role,
    agent,
    task,
    timeoutMs,
  } = options;
  const requestId = makeRequestId();
  nodeCounter += 1;
  const nodeId = `exp-${experimentId}-${role}-${nodeCounter}`;
  const boundedTimeout = Math.min(
    Math.max(1000, Number(timeoutMs) || 60 * 60 * 1000),
    MAX_SUBAGENT_TIMEOUT_MS,
  );
  const response = await new Promise((resolve, reject) => {
    let timer;
    let unsubscribe;
    const done = (value) => {
      clearTimeout(timer);
      try {
        unsubscribe?.();
      } catch {}
      resolve(value);
    };
    timer = setTimeout(() => {
      try {
        pi.events.emit("prompt-template:subagent:cancel", {
          requestId,
          ownerRunId,
          nodeId,
        });
      } catch {}
      try {
        unsubscribe?.();
      } catch {}
      reject(new Error(`${role} subagent response timed out after ${boundedTimeout} ms`));
    }, boundedTimeout);
    unsubscribe = pi.events.on(RESPONSE_EVENT, (payload) => {
      if (!payload || payload.requestId !== requestId) return;
      if (payload.ownerRunId !== ownerRunId || payload.nodeId !== nodeId) return;
      done(payload);
    });
    pi.events.emit(REQUEST_EVENT, {
      requestId,
      ownerRunId,
      nodeId,
      agent,
      task,
      context: "fresh",
      cwd: ctx.cwd,
      timeoutMs: boundedTimeout,
      result: { kind: "text" },
    });
  });
  return { response, text: extractDelegationText(response) };
}

function writeResultFile(cwd, resultPath, text) {
  const target = path.resolve(cwd, resultPath);
  fs.mkdirSync(path.dirname(target), { recursive: true });
  fs.writeFileSync(target, String(text ?? ""), "utf-8");
  return target;
}

async function pauseCampaignOnTransient(
  pi,
  ctx,
  campaignId,
  role,
  expId,
  agent,
  status,
  errorText,
) {
  const reason = `${role} subagent ${status}: ${trimForNotify(errorText || "transient failure", 900)}`;
  try {
    await runCli(
      pi,
      ctx.cwd,
      ["campaign-pause", "--run-id", campaignId, "--reason", reason, "--json"],
      { timeout: 120_000 },
    );
  } catch {}
  const message = [
    `campaign ${campaignId}: paused_checkpoint at ${role} ${expId} (${agent}).`,
    "The experiment backup and campaign checkpoint are preserved; no rejection/rollback was recorded.",
    "Switch provider / fix the transient failure, then rerun `/loop/dev/challenge/run_all` WITHOUT --fresh to resume the same experiment.",
    trimForNotify(reason, 1200),
  ].join("\n");
  ctx.ui?.setStatus?.("challenge-loop", undefined);
  ctx.ui?.notify?.(message, "error");
  try {
    pi.appendEntry?.("challenge-loop", {
      command: "run_all",
      campaignId,
      pausedAt: { role, experimentId: expId, agent, status, reason },
      noGitCommitOrPush: true,
    });
  } catch {}
  return { code: 2, stdout: "", stderr: message };
}

async function runAllCampaign(pi, args, ctx) {
  const lockPath = path.join(challengeDir(ctx.cwd), ".orchestrator.lock");
  fs.mkdirSync(path.dirname(lockPath), { recursive: true });
  if (campaignLoopActive) {
    ctx.ui?.notify?.(
      "A challenge-loop run_all campaign orchestrator is already active in this session.",
      "error",
    );
    return { code: 1, stdout: "", stderr: "already active" };
  }
  let lockFd;
  let acquired = false;
  for (let attempt = 0; attempt < 2 && !acquired; attempt += 1) {
    try {
      lockFd = fs.openSync(lockPath, "wx");
      fs.writeFileSync(
        lockFd,
        JSON.stringify(
          {
            pid: process.pid,
            startedAt: new Date().toISOString(),
            command: "run_all",
            note: "single active campaign orchestrator lock",
          },
          null,
          2,
        ),
      );
      acquired = true;
    } catch (error) {
      if (error?.code !== "EEXIST") {
        const message = error instanceof Error ? error.message : String(error);
        ctx.ui?.notify?.(`Could not acquire orchestrator lock: ${message}`, "error");
        return { code: 1, stdout: "", stderr: message };
      }
      let existing = null;
      try {
        existing = JSON.parse(fs.readFileSync(lockPath, "utf8"));
      } catch {}
      const pid = Number(existing?.pid);
      const alive = processAlive(pid);
      const sameProcessStale = pid === process.pid && !campaignLoopActive;
      if (!alive || sameProcessStale) {
        try {
          fs.unlinkSync(lockPath);
        } catch {}
        continue;
      }
      ctx.ui?.notify?.(
        "A challenge-loop run_all campaign orchestrator is already active (lock: loop/dev/challenge/.orchestrator.lock). Wait for it to finish before starting another.",
        "error",
      );
      return { code: 1, stdout: "", stderr: "already active" };
    }
  }
  if (!acquired) {
    const message = "Could not acquire orchestrator lock after clearing stale lock.";
    ctx.ui?.notify?.(message, "error");
    return { code: 1, stdout: "", stderr: message };
  }
  campaignLoopActive = true;

  const sanitizedArgs = args.filter((arg) => arg !== "--json");
  try {
    if (!orchestratorAvailable(pi)) {
      // Fallback for environments without the subagents extension: drive the
      // deterministic engine with optional external worker/analyst hooks.
      const fallback = await runCli(
        pi,
        ctx.cwd,
        ["run-all", "--json", ...sanitizedArgs],
        { timeout: MAX_CLI_TIMEOUT_MS },
      );
      ctx.ui?.notify?.(
        trimForNotify(fallback.stdout || fallback.stderr || "run_all finished"),
        fallback.code === 0 ? "info" : "error",
      );
      return fallback;
    }

    const initResult = await runCli(
      pi,
      ctx.cwd,
      ["campaign-init", "--json", ...sanitizedArgs],
      { timeout: 120_000 },
    );
    const initPayload = parseJsonLoose(initResult.stdout);
    if (initResult.code !== 0 || !initPayload?.campaign_id) {
      const msg = `campaign-init failed: ${trimForNotify(initResult.stderr || initResult.stdout)}`;
      ctx.ui?.notify?.(msg, "error");
      return { code: initResult.code || 2, stdout: initResult.stdout ?? "", stderr: msg };
    }
    const campaignId = String(initPayload.campaign_id);
    const terminal = new Set(["completed", "completed_with_blocked", "failed_preflight"]);
    if (terminal.has(String(initPayload.status))) {
      const text = JSON.stringify(initPayload);
      ctx.ui?.notify?.(`campaign ${campaignId}: ${initPayload.status}\n${trimForNotify(text)}`, "info");
      return { code: initPayload.status === "failed_preflight" ? 2 : 0, stdout: text, stderr: "" };
    }

    while (true) {
      ctx.ui?.setStatus?.("challenge-loop", `campaign ${campaignId}: running`);
      const stepResult = await runCli(
        pi,
        ctx.cwd,
        ["campaign-step", "--run-id", campaignId, "--json"],
        { timeout: MAX_CLI_TIMEOUT_MS },
      );
      const action = parseJsonLoose(stepResult.stdout);
      if (stepResult.code !== 0 || !action) {
        const msg = `campaign-step failed: ${trimForNotify(stepResult.stderr || stepResult.stdout)}`;
        ctx.ui?.notify?.(msg, "error");
        return { code: stepResult.code || 2, stdout: stepResult.stdout ?? "", stderr: msg };
      }
      if (action.action === "done") {
        const summary = [
          `campaign ${action.campaign_id}: ${action.status}`,
          `experiments=${action.experiments_completed ?? 0}, accepted=${action.accepted_experiments ?? 0}`,
          `pending=${action.hypotheses_pending ?? 0}, needs_human_review=${action.needs_human_review ?? 0}`,
          `report=${action.report_path}`,
          `summary=${action.summary_path}`,
        ].join("\n");
        ctx.ui?.setStatus?.("challenge-loop", undefined);
        ctx.ui?.notify?.(trimForNotify(summary), action.status === "failed_preflight" ? "error" : "info");
        try {
          pi.appendEntry?.("challenge-loop", {
            command: "run_all",
            campaignId,
            campaignStatus: action.status,
            resultPreview: summary,
            noGitCommitOrPush: true,
          });
        } catch {}
        return { code: action.status === "failed_preflight" ? 2 : 0, stdout: JSON.stringify(action), stderr: "" };
      }
      if (action.action === "worker" || action.action === "analyst") {
        const role = action.action;
        const agent = role === "worker" ? "worker" : "reviewer";
        const expId = String(action.experiment_id);
        ctx.ui?.setStatus?.(
          "challenge-loop",
          `campaign ${campaignId}: ${role} for ${expId} (${action.hypothesis_id})`,
        );
        let responseStatus = "failed";
        let resultText = "";
        try {
          const delegated = await delegateSerialSubagent(pi, ctx, {
            ownerRunId: campaignId,
            experimentId: expId,
            role,
            agent,
            task: action.prompt || `Read ${action.prompt_path} and perform the ${role} task.`,
            timeoutMs: action.timeout_ms,
          });
          responseStatus = String(delegated.response?.status ?? "failed");
          if (responseStatus !== "completed") {
            const errorText = String(delegated.response?.error ?? "");
            if (isTransientSubagentFailure(responseStatus, errorText)) {
              return await pauseCampaignOnTransient(
                pi,
                ctx,
                campaignId,
                role,
                expId,
                agent,
                responseStatus,
                errorText,
              );
            }
            const detached = /detached for intercom coordination/i.test(errorText);
            resultText = JSON.stringify({
              status: role === "worker"
                ? (detached ? "needs_human_review" : "failed")
                : (detached ? "needs_human_review" : "reject"),
              verdict: role === "analyst"
                ? (detached ? "needs_human_review" : "reject")
                : undefined,
              summary: detached
                ? `${agent} detached for intercom coordination; supervisor decision required`
                : `${agent} subagent status=${responseStatus}`,
              error: errorText,
            });
          } else {
            resultText = delegated.text;
          }
        } catch (error) {
          const message = error instanceof Error ? error.message : String(error);
          responseStatus = "failed";
          if (isTransientSubagentFailure("failed", message)) {
            return await pauseCampaignOnTransient(
              pi,
              ctx,
              campaignId,
              role,
              expId,
              agent,
              "failed",
              message,
            );
          }
          resultText = JSON.stringify({
            status: role === "worker" ? "failed" : "reject",
            verdict: role === "analyst" ? "reject" : undefined,
            summary: message,
            error: message,
          });
        }
        writeResultFile(ctx.cwd, action.result_path, resultText);
        const submitArgs = [
          "campaign-submit",
          "--run-id",
          campaignId,
          "--experiment-id",
          expId,
          "--role",
          role,
          "--result-path",
          action.result_path,
          "--status",
          responseStatus === "completed" ? "completed" : "failed",
          "--json",
        ];
        const submitResult = await runCli(pi, ctx.cwd, submitArgs, { timeout: 120_000 });
        if (submitResult.code !== 0) {
          const msg = `campaign-submit failed: ${trimForNotify(submitResult.stderr || submitResult.stdout)}`;
          ctx.ui?.notify?.(msg, "error");
          return { code: submitResult.code || 2, stdout: submitResult.stdout ?? "", stderr: msg };
        }
        continue;
      }
      if (action.action === "continue") {
        continue;
      }
      const msg = `unexpected campaign action: ${JSON.stringify(action).slice(0, 1000)}`;
      ctx.ui?.notify?.(msg, "error");
      return { code: 2, stdout: JSON.stringify(action), stderr: msg };
    }
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    ctx.ui?.notify?.(`run_all campaign failed: ${message}`, "error");
    return { code: 2, stdout: "", stderr: message };
  } finally {
    campaignLoopActive = false;
    ctx.ui?.setStatus?.("challenge-loop", undefined);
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
      description: "List challenge specs, statuses, open hypotheses and validation findings",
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
      description: "Autonomous long-running development campaign: probes, all four model families, hypotheses and experiments; no commits/pushes",
      handler: async (args, ctx) => {
        const parts = String(args ?? "").trim().split(/\s+/).filter(Boolean);
        await runAllCampaign(pi, parts, ctx);
      },
      getArgumentCompletions: simpleCompletions([
        "--fresh",
        "--hours",
        "--until",
        "--max-experiments",
        "--json",
      ]),
    },
    {
      name: "loop/dev/challenge/dataset",
      description: "Isolated development dataset/fixture check (one dataset only; never commits or pushes)",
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
      description: "Isolated development model case run (fast single-split default; --full for notebook-scale; no commits/pushes)",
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
      description: "Generate a development-only challenge/campaign status report",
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
