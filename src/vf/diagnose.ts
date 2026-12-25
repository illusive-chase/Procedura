/**
 * Short-lived subprocess bridge to the pluggable Python VF 3D diagnosis engine (`vf/diagnose.py`).
 *
 * Strictly read-only: only produces structured part-level 3D residual diagnostics
 * (`vf_diagnosis.json`) and an optional Critic hint block. Never mutates SCAD,
 * never applies placements, never adds parts, and never relaxes regression gates.
 */

import { existsSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join, resolve } from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const REPO_ROOT = resolve(fileURLToPath(new URL("../..", import.meta.url)));

export interface VfDiagnoseConfig {
  /** Registered FieldProvider name (e.g. "v739_x", "oracle_mesh"). */
  provider: string;
  /** Target identifier (curve739 short/full ID) or local mesh path for oracle_mesh. */
  target: string;
  /** Optional Python executable override. Defaults to mvs conda env for v739_x, else python3. */
  python?: string;
  /** Device string passed to provider ("auto", "cuda:0", "cpu"). Default "auto". */
  device?: string;
  /** Hard per-process CUDA memory cap in GiB (default 4.5). */
  maxVramGib?: number;
  /** Number of top fault parts to surface to Critic (default 3). */
  topK?: number;
  /** Optional manifest JSON mapping short_id -> curve739_name. */
  manifestPath?: string;
  /** Subprocess timeout in milliseconds (default 180000). */
  timeoutMs?: number;
  /**
   * Step 4B opt-in gate: allow triggering a Direct Refine patch without a native
   * Critic `[HIGH]` tag when and only when high-confidence VF `[HIGH]` Top-K
   * faults intersect with Critic `[MED]` issues carrying an actionable `FIX:`.
   * Default false (strict Step 4A read-only Critic hint).
   */
  dualConfirmMed?: boolean;
}

export interface VfPartResidual {
  module: string;
  mean_residual: number;
  p90_residual: number;
  max_residual: number;
  frac_high: number;
  rel_span_pct: number;
  n_samples: number;
  severity: "high" | "med" | "ok";
}

export interface VfDiagnosisResult {
  schema: number;
  status: "ok" | "abstained" | "error";
  provider: string;
  field_name?: string;
  target: string;
  abstained: boolean;
  abstain_reason: string | null;
  injected: boolean;
  critic_hint_text: string;
  registration: Record<string, unknown>;
  parts_ranked: VfPartResidual[];
  top_faults: VfPartResidual[];
  timings_s?: Record<string, number>;
}

function resolveVfPython(config: VfDiagnoseConfig): string {
  if (config.python && existsSync(config.python)) return config.python;
  if (config.provider === "v739_x") {
    for (const cand of [
      join(homedir(), "miniforge3/envs/mvs/bin/python"),
      join(homedir(), "miniconda3/envs/mvs/bin/python"),
    ]) {
      if (existsSync(cand)) return cand;
    }
  }
  return "python3";
}

export async function runVfDiagnosis(opts: {
  config: VfDiagnoseConfig;
  partsMetaPath: string;
  unionStlPath: string;
  runDir: string;
  outputJsonPath: string;
  log?: (msg: string) => void;
}): Promise<VfDiagnosisResult | null> {
  const { config, partsMetaPath, unionStlPath, runDir, outputJsonPath, log } = opts;
  if (!existsSync(partsMetaPath)) {
    log?.(`  vf (${config.provider}): skipped — missing ${partsMetaPath}`);
    return null;
  }

  const py = resolveVfPython(config);
  const args = [
    "-m", "vf.diagnose",
    "--provider", config.provider,
    "--target", config.target,
    "--parts-meta", partsMetaPath,
    "--run-dir", runDir,
    "--union-stl", unionStlPath,
    "--output-json", outputJsonPath,
    "--device", config.device ?? "auto",
    "--max-vram-gib", String(config.maxVramGib ?? 4.5),
    "--top-k", String(config.topK ?? 3),
  ];
  if (config.manifestPath) {
    args.push("--manifest", config.manifestPath);
  }

  const timeoutMs = config.timeoutMs ?? 180_000;
  try {
    await new Promise<void>((res, rej) => {
      const child = spawn(py, args, {
        cwd: REPO_ROOT,
        stdio: ["ignore", "pipe", "pipe"],
      });
      let stderr = "";
      let stdout = "";
      child.stdout.on("data", (d: Buffer) => { stdout += d.toString("utf8"); });
      child.stderr.on("data", (d: Buffer) => { stderr += d.toString("utf8"); });

      const timer = setTimeout(() => {
        child.kill("SIGKILL");
        rej(new Error(`VF diagnosis timed out after ${timeoutMs}ms`));
      }, timeoutMs);

      child.on("error", (err) => {
        clearTimeout(timer);
        rej(err);
      });
      child.on("close", (code) => {
        clearTimeout(timer);
        if (code !== 0) {
          rej(new Error(`VF diagnosis exited ${code}: ${(stderr || stdout).slice(-600)}`));
        } else {
          res();
        }
      });
    });

    if (!existsSync(outputJsonPath)) {
      log?.(`  vf (${config.provider}): warning — output JSON not produced`);
      return null;
    }
    return JSON.parse(readFileSync(outputJsonPath, "utf8")) as VfDiagnosisResult;
  } catch (err) {
    log?.(`  vf (${config.provider}): non-fatal error — ${(err as Error).message.slice(0, 300)}`);
    return null;
  }
}
