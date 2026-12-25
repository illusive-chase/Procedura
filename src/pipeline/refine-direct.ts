/**
 * Direct refine — the same context → critic → fix cycle, run as a pipeline
 * instead of as an agent.
 *
 * ## Why this replaces the agent loop
 *
 * The agent version gave the model seventeen tools and asked it to sequence
 * them itself: render, then diagnose, then measure, then pick one of six edit
 * tools, then compile, then render again, then accept or revert. Measured on a
 * 19-part assault buggy, one run spent **53 tool calls to land 3 accepted
 * edits**. Twenty-five of those calls were `read_scad` — the model paging the
 * source back in a module at a time, because we never gave it the file, while
 * the draft stage next door puts the whole buffer in every prompt. Two of six
 * cycles ended in a revert having produced nothing at all.
 *
 * None of those seven steps is a decision. The order never varies, and every
 * deviation from it was a bug we then wrote scaffolding to contain: a nudge for
 * when the model stopped early, a call cap for when nudging blew the context
 * window, a transaction log for when it forgot to accept, a facet-ratio rescue
 * for when `edit_full` silently re-authored the model at 1/30 the detail.
 *
 * So the sequence is code now, and the model does the two things that actually
 * need judgement: **what is wrong** (critic) and **what the corrected code is**
 * (patch). Two LLM calls per cycle, no tools, no transcript growth across
 * cycles — each patch call is fresh, so a long refine can't blow the window.
 *
 * ## The cycle
 *
 *   compile → render 7 views → measure connectivity
 *          → CRITIC  (vision call → prioritised issue list)
 *          → measure the flagged modules (world bboxes + pairwise gaps)
 *          → PATCH   (one call → new module bodies / placements)
 *          → apply → compile → regression gates → keep or revert
 *
 * Reverting is a plain assignment here: the buffer is a string, the previous
 * value is the previous string. That is the whole of what `edit-transaction.ts`,
 * `accept_edit` and `revert_edit` were for.
 */

import { fileURLToPath } from "node:url";
import { join } from "node:path";
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { basename } from "node:path";

import type { CanonicalPart } from "@harness/template/llm/protocol";

import { resolveWorkspace } from "../config/workspace.ts";
import { resolveModel, DEFAULT_MODEL } from "../config/models.ts";
import type { ModelRef } from "@harness/template/types";
import { routeForModel } from "../llm/routes.ts";
import { generateWithRetry } from "../llm/generate.ts";
import { createSessionState, pad, type SessionProceduraState } from "../tools/state.ts";
import { ensureConnectivity } from "../tools/connectivity-cache.ts";
import { buildDiagnoseLeadText } from "../tools/diagnose.ts";
import { compileScad } from "../scad/compile.ts";
import { renderPartsColorViews } from "../render/parts_color.ts";
import { listTopLevelModules, compileModuleInAssembly } from "../scad/parts.ts";
import { loadSTL, computeBBox } from "../mesh/stl.ts";
import { parsePatchResponse, applyPatch } from "./refine-patch.ts";
import { writeFinalOutputs, DEFAULT_REFINE_STEPS } from "./refine.ts";
import type { RefineOpts, RefineResult } from "./refine.ts";
import { timeStage } from "./stage-timer.ts";
import { createStageEmitter } from "../trajectory/emitter.ts";
import { runVfDiagnosis, type VfDiagnosisResult, type VfPartResidual } from "../vf/diagnose.ts";

const DIAGNOSE_PROMPT_PATH = fileURLToPath(new URL("./diagnose-prompt.md", import.meta.url));
const PATCH_PROMPT_PATH = fileURLToPath(new URL("./refine-patch-prompt.md", import.meta.url));

/** The fixed review set: the six ortho faces plus the hero isometric. */
const REFINE_VIEWS = [
  "front", "back", "left", "right", "top", "bottom", "isometric",
] as const;

const RENDER_SIZE = Number(process.env["PROCEDURA_FEEDBACK_RENDER_SIZE"] ?? "1024") || 1024;
/** Patch attempts per cycle: one, plus repairs when it fails to parse/compile. */
const PATCH_MAX_ATTEMPTS = 3;
/** A rewrite that drops below this fraction of the prior facet count is a
 *  regression, not a fix — the same guard that caught `edit_full` gutting. */
const MIN_FACET_RATIO = Number(process.env["PROCEDURA_REFINE_MIN_FACET_RATIO"] ?? 0.8);

/**
 * The floor used when the reviewer has asked for geometry to be REMOVED.
 *
 * The gate exists to catch a model re-authoring a part more simply than it was.
 * It cannot, on facet count alone, tell that apart from a model deleting
 * geometry that should never have been there — and deleting is sometimes
 * exactly the fix. On a GPT-5.6 run the critic reported "clipping solids
 * envelop the entire model"; the repair took it from 4,835,310 to 3,160,414
 * facets, the gate called that 65% and rejected it, and the model re-proposed
 * the same fix in the next two cycles to be rejected identically. Three of six
 * cycles spent deadlocked against a correct patch.
 *
 * So when the diagnosis itself asks for removal, the floor drops. Not removed —
 * a repair that deletes four fifths of the model is still far more likely to be
 * gutting than surgery.
 */
const REMOVAL_FACET_RATIO = Number(process.env["PROCEDURA_REFINE_REMOVAL_FACET_RATIO"] ?? 0.4);

/**
 * How many consecutive cycles may end with no accepted edit before the run
 * stops.
 *
 * A cycle that lands nothing leaves the buffer untouched, so the next cycle
 * renders the same geometry, gets the same diagnosis, and proposes the same
 * patch. On a GPT-5.6 run that loop ran five times: cycles 2 through 6 each
 * burned a critic call and three patch attempts against an unchanged model, 15
 * rejected patch calls in all, every rejection inside a cycle identical to the
 * others. 32 of 47 minutes spent re-deriving one answer that was already
 * refused.
 *
 * Two rather than one, because the critic and the patcher are both stochastic
 * and one cycle can fail by luck. Two identical failures is not luck.
 */
const MAX_BARREN_CYCLES = Math.max(1, Number(process.env["PROCEDURA_REFINE_MAX_BARREN"] ?? 2));

/** Rejection text with all numbers flattened, so "3,160,414 facets" and
 *  "3,160,428 facets" compare equal — the same complaint, not a new one. */
export function rejectionShape(text: string): string {
  return text.replace(/[\d,.]+/g, "N").slice(0, 400);
}

/**
 * Does the reviewer want geometry gone?
 *
 * Deliberately narrow: it matches words that describe UNWANTED geometry, not
 * every mention of a change. "Make the hood smaller" is not removal; "a stray
 * block envelops the cockpit" is.
 */
export function diagnosisAsksForRemoval(diagnosis: string): boolean {
  return /\b(remove|removing|removal|delete|deleting|stray|leftover|left-over|spurious|extraneous|extra solid|clipping solid|envelop|enclos\w*|encas\w*|obscur\w*|blocks? the view|should not be there|shouldn't be there)\b/i
    .test(diagnosis);
}
/** Markdown fence, built rather than written, so this source stays greppable. */
const FENCE = "`".repeat(3);

// ──────────────────────────────────────────────────────────────────────────
// Diagnosis parsing
// ──────────────────────────────────────────────────────────────────────────

/**
 * Does the diagnosis list at least one HIGH issue?
 *
 * The reviewer prompt specifies NUMBERED issue lines —
 * `1. [HIGH] [modules: a, b] <problem>. FIX: <direction>` — so the tag sits
 * after an enumerator, not at the start of the line. An earlier version of this
 * matched only a leading/bulleted tag and therefore read a diagnosis with four
 * HIGH issues as clean, ending the refine on its first cycle having changed
 * nothing. Accept a numbered, bulleted, or bare tag; require the tag to open
 * the issue so prose like "no [HIGH] issues remain" cannot trip it.
 */
export function hasHighIssue(diagnosis: string): boolean {
  return /^[ \t]*(?:\d+[.)]|[-*])?[ \t]*\[HIGH\]/im.test(diagnosis);
}

export interface ParsedDiagnosisIssue {
  /** 1-based position in the diagnosis issue list. */
  index: number;
  severity: "HIGH" | "MED" | "LOW";
  /** Module names explicitly cited inside `[modules: ...]`, empty if absent or `(new:...)`. */
  modules: string[];
  /** True when the entry asks to add a missing module via `(new:...)`. */
  isNewModule: boolean;
  /** True when the entry includes a concrete, non-empty `FIX:` instruction. */
  hasActionableFix: boolean;
  /** Complete text of this issue entry (including any wrapped continuation lines). */
  raw: string;
}

export interface DualConfirmModuleRecord {
  edits: number;
  lastPreEditResidual: number;
}

export interface DualConfirmMatch {
  issue: ParsedDiagnosisIssue;
  /** Top-level SCAD modules confirmed by BOTH VF `[HIGH]` top_faults and this Critic `[MED]` issue. */
  confirmedModules: string[];
  /** Corresponding VF fault entries, sorted by `mean_residual` descending. */
  vfFaults: VfPartResidual[];
}

const ISSUE_START_RE = /^[ \t]*(?:\d+[.)]|[-*])?[ \t]*\[(HIGH|MED|LOW)\]\s*/i;
const NOOP_FIX_RE = /^(?:none|n\/a|na|no\s*change|nochange|nothing|nil)\.?$/i;

/**
 * Parse structured Critic diagnosis lines into issue entries while preserving
 * explicit `[modules: ...]` attribution and actionable `FIX:` presence.
 */
export function parseDiagnosisIssues(diagnosis: string): ParsedDiagnosisIssue[] {
  const entries: { severity: "HIGH" | "MED" | "LOW"; lines: string[] }[] = [];
  let current: { severity: "HIGH" | "MED" | "LOW"; lines: string[] } | null = null;

  for (const line of diagnosis.split(/\r?\n/)) {
    const start = ISSUE_START_RE.exec(line);
    if (start) {
      if (current) entries.push(current);
      current = {
        severity: start[1]!.toUpperCase() as "HIGH" | "MED" | "LOW",
        lines: [line.trim()],
      };
      continue;
    }
    if (!current) continue;
    const trimmed = line.trim();
    if (!trimmed || /^(?:SUMMARY|ISSUES)\s*:/i.test(trimmed)) {
      entries.push(current);
      current = null;
      continue;
    }
    current.lines.push(trimmed);
  }
  if (current) entries.push(current);

  return entries.map((entry, idx) => {
    const raw = entry.lines.join(" ");
    const modTag = /\[modules:\s*([^\]]+)\]/i.exec(raw);
    const modBody = modTag ? modTag[1]!.trim() : "";
    const isNewModule = /\(\s*new\s*:/i.test(modBody);
    const modules: string[] = [];
    if (modBody && !isNewModule) {
      // Never treat `attach_to: <neighbour>` metadata as a faulted module.
      const beforeAttach = modBody.split(/\battach_to\s*:/i)[0] ?? modBody;
      const seen = new Set<string>();
      for (const m of beforeAttach.matchAll(/\b([A-Za-z_][A-Za-z0-9_]*)\b/g)) {
        const name = m[1]!;
        if (!seen.has(name)) {
          seen.add(name);
          modules.push(name);
        }
      }
    }
    const fixMatch = /\bFIX:\s*(.+)$/is.exec(raw);
    const fixText = fixMatch ? fixMatch[1]!.trim() : "";
    const hasActionableFix = Boolean(fixText) && !NOOP_FIX_RE.test(fixText);
    return {
      index: idx + 1,
      severity: entry.severity,
      modules,
      isNewModule,
      hasActionableFix,
      raw,
    };
  });
}

/** Default per-module ceiling for dual-confirmed `[MED]` edits (prevents oscillation / max-steps overrun). */
const DUAL_CONFIRM_MAX_EDITS_PER_MODULE = 2;
/** Minimum relative VF `mean_residual` drop required to authorise a 2nd dual-confirmed edit on the same module. */
const DUAL_CONFIRM_MIN_IMPROVEMENT_FRAC = 0.10;

/**
 * Step 4B Dual-Confirmed VF + Critic Gate:
 * Returns Critic `[MED]` issues that carry an explicit actionable `FIX:` and
 * explicitly attribute an existing top-level module which VF ALSO flagged as a
 * high-confidence `[HIGH]` Top-K fault (never when VF abstained/skipped, never
 * for `(new:...)` additions, and never repeating a module that failed to improve).
 */
export function findVfDualConfirmedIssues(opts: {
  diagnosis: string;
  vfResult: VfDiagnosisResult | null;
  knownModules: readonly string[];
  dualConfirmHistory?: ReadonlyMap<string, DualConfirmModuleRecord>;
  maxEditsPerModule?: number;
  minImprovementFrac?: number;
}): DualConfirmMatch[] {
  const {
    diagnosis,
    vfResult,
    knownModules,
    dualConfirmHistory,
    maxEditsPerModule = DUAL_CONFIRM_MAX_EDITS_PER_MODULE,
    minImprovementFrac = DUAL_CONFIRM_MIN_IMPROVEMENT_FRAC,
  } = opts;

  if (!vfResult || vfResult.status !== "ok" || vfResult.abstained || !vfResult.injected) {
    return [];
  }
  const knownSet = new Set(knownModules);
  const eligibleVfFaults = new Map<string, VfPartResidual>();
  for (const fault of vfResult.top_faults ?? []) {
    if (fault.severity !== "high" || !knownSet.has(fault.module)) continue;
    const prev = dualConfirmHistory?.get(fault.module);
    if (prev) {
      if (prev.edits >= maxEditsPerModule) continue;
      const denom = Math.max(prev.lastPreEditResidual, 1e-6);
      const relDrop = (prev.lastPreEditResidual - fault.mean_residual) / denom;
      if (relDrop < minImprovementFrac) continue;
    }
    eligibleVfFaults.set(fault.module, fault);
  }
  if (eligibleVfFaults.size === 0) return [];

  const matches: DualConfirmMatch[] = [];
  for (const issue of parseDiagnosisIssues(diagnosis)) {
    if (issue.severity !== "MED" || issue.isNewModule || !issue.hasActionableFix) continue;
    const confirmed = issue.modules.filter((m) => eligibleVfFaults.has(m));
    if (confirmed.length === 0) continue;
    const vfFaults = confirmed
      .map((m) => eligibleVfFaults.get(m)!)
      .sort((a, b) => b.mean_residual - a.mean_residual);
    matches.push({ issue, confirmedModules: confirmed, vfFaults });
  }
  return matches;
}

/**
 * Module names the reviewer named, in the order it named them. Matched against
 * the buffer's real module list so a hallucinated or misspelled name is dropped
 * rather than sent to the measurer.
 */
export function flaggedModules(diagnosis: string, known: readonly string[]): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  // Word-boundary scan over the whole diagnosis: the reviewer cites modules both
  // inside `[modules: …]` tags and inline in prose, and we want both.
  for (const name of known) {
    const at = new RegExp(`\\b${name}\\b`).exec(diagnosis);
    if (at) out.push(name);
  }
  // Order by first mention so the highest-severity issue's modules come first.
  out.sort((a, b) => diagnosis.indexOf(a) - diagnosis.indexOf(b));
  return out.filter((n) => (seen.has(n) ? false : (seen.add(n), true)));
}

// ──────────────────────────────────────────────────────────────────────────
// Measurement
// ──────────────────────────────────────────────────────────────────────────

interface WorldBox { min: [number, number, number]; max: [number, number, number] }

const fmt = (n: number): string => Number(n.toFixed(1)).toString();

function boxText(b: WorldBox): string {
  const size = [0, 1, 2].map((a) => b.max[a]! - b.min[a]!);
  return `x[${fmt(b.min[0])}..${fmt(b.max[0])}] y[${fmt(b.min[1])}..${fmt(b.max[1])}] ` +
    `z[${fmt(b.min[2])}..${fmt(b.max[2])}]  size ${size.map(fmt).join(" × ")} mm`;
}

function pairText(aName: string, a: WorldBox, bName: string, b: WorldBox): string {
  const axes = ["x", "y", "z"] as const;
  const parts: string[] = [];
  for (let i = 0; i < 3; i++) {
    const lo = Math.max(a.min[i]!, b.min[i]!);
    const hi = Math.min(a.max[i]!, b.max[i]!);
    const aLen = Math.max(1e-6, a.max[i]! - a.min[i]!);
    parts.push(hi >= lo
      ? `${axes[i]}: overlap ${fmt(hi - lo)}mm (${((hi - lo) / aLen * 100).toFixed(0)}% of ${aName})`
      : `${axes[i]}: GAP ${fmt(lo - hi)}mm`);
  }
  return `${aName} ↔ ${bName}:  ${parts.join("  |  ")}`;
}

/**
 * Measure the flagged modules at their true assembly placement.
 *
 * This is the step the agent had to remember to take (`module_context` with
 * `with_measurements: true`), and frequently didn't — which is how a cycle
 * ended up guessing a magnitude, missing, and spending the next cycle undoing
 * itself. Here it always runs, on exactly the modules the critic named.
 */
async function measureModules(
  scad: string, names: readonly string[], workDir: string,
): Promise<string> {
  if (names.length === 0) return "";
  const boxes = new Map<string, WorldBox>();
  for (const name of names) {
    try {
      const stl = await compileModuleInAssembly(scad, name, join(workDir, `m_${name}`));
      if (!stl) continue;
      const bb = computeBBox(loadSTL(stl));
      boxes.set(name, { min: bb.min as [number, number, number], max: bb.max as [number, number, number] });
    } catch { /* unmeasurable module — omit it rather than fail the cycle */ }
  }
  if (boxes.size === 0) return "";

  const lines = ["=== MEASURED WORLD GEOMETRY (exact — derive your numbers from these) ==="];
  for (const [name, b] of boxes) lines.push(`  ${name}:  ${boxText(b)}`);
  const entries = [...boxes.entries()];
  if (entries.length > 1) {
    lines.push("", "Pairwise (positive = interpenetration depth, GAP = air between them):");
    for (let i = 0; i < entries.length; i++) {
      for (let j = i + 1; j < entries.length; j++) {
        lines.push(`  ${pairText(entries[i]![0], entries[i]![1], entries[j]![0], entries[j]![1])}`);
      }
    }
  }
  return lines.join("\n") + "\n";
}

// ──────────────────────────────────────────────────────────────────────────
// The driver
// ──────────────────────────────────────────────────────────────────────────

export async function runDirectRefine(opts: RefineOpts): Promise<RefineResult> {
  const workspace = resolveWorkspace(opts.outputDir);
  const state = createSessionState(
    workspace,
    opts.artifactsSubdir ? { artifactsSubdir: opts.artifactsSubdir } : undefined,
  );
  const exportStl = opts.exportStl ?? false;
  const modelKey = opts.model ?? DEFAULT_MODEL;
  const model: ModelRef = resolveModel(modelKey);
  const route = routeForModel(modelKey);
  const maxCycles = opts.maxSteps ?? DEFAULT_REFINE_STEPS;
  state.maxRefineSteps = maxCycles;

  const criticSystem = readFileSync(DIAGNOSE_PROMPT_PATH, "utf8");
  const patchSystem = readFileSync(PATCH_PROMPT_PATH, "utf8");
  // In a text-only run there is no image.png, so the TARGET the critic compares
  // renders against is the spec sentence. Both call sites take this block whole,
  // so neither has to know which mode it is in.
  const referenceParts: CanonicalPart[] = workspace.hasImage
    ? [
        { kind: "text", text: "REFERENCE image (target):" },
        { kind: "image", data: readFileSync(workspace.imagePath).toString("base64"), mimeType: "image/png" },
      ]
    : [{
        kind: "text",
        text: "TARGET — there is NO reference image for this object. The text " +
              "specification is the complete and only target:\n\n" + workspace.text,
      }];

  const log = (s: string): void => console.log(s);
  const emitter = opts.trajectorySink
    ? createStageEmitter({
        sink: opts.trajectorySink,
        sessionId: "refine-direct",
        workspaceDir: workspace.rootDir,
        source: "refine-direct",
        modelId: model.modelId,
      })
    : null;
  const emit = (type: string, payload?: Record<string, unknown>): void => {
    emitter?.emit(type, payload);
  };
  log(`\n=== ${opts.bannerLabel ?? "Procedura refine (direct)"} ===`);
  log(`  workspace:     ${workspace.rootDir}`);
  log(`  model:         ${model.modelId}`);
  log(`  max-cycles:    ${maxCycles}`);
  log(`  refine-steps:  ${state.refineStepsDir}`);
  if (opts.vf) {
    const vfMode = opts.vf.dualConfirmMed ? "dual-confirm MED gate" : "read-only Critic hint";
    log(`  vf-diagnose:   provider=${opts.vf.provider} target=${opts.vf.target} (${vfMode})`);
  }
  log(``);

  // The STL for the CURRENT buffer, or null when it needs (re)building.
  //
  // Deliberately not state.latestStlPath: that field is pre-seeded with
  // draft.stl, which is a LAZY-UNION export. Overlapping solids are left
  // unmerged there, so its facet count is not comparable to a normal compile's
  // — using it as the regression baseline would make the very first patch look
  // like it destroyed detail and get it thrown away. Starting at null forces
  // one honest compile before the first comparison, and every later cycle
  // reuses the STL the patch verification already produced.
  let builtStl: string | null = null;
  /** Consecutive cycles that accepted nothing. */
  let barren = 0;
  let verdict: RefineResult["verdict"] = "max-steps";
  let summary = "(no summary)";
  let accepted = 0;
  let llmCalls = 0;
  /** Per-module history of accepted dual-confirmed `[MED]` edits for convergence & loop protection. */
  const dualConfirmHistory = new Map<string, DualConfirmModuleRecord>();

  for (let cycle = 1; cycle <= maxCycles; cycle++) {
    if (opts.signal?.aborted) { verdict = "aborted"; break; }
    state.refineStep = cycle;
    const stepDir = join(state.refineStepsDir, `step_${pad(cycle)}`);
    mkdirSync(stepDir, { recursive: true });
    log(`--- cycle ${cycle}/${maxCycles} ---`);
    emit("refine.cycle.started", { cycle, maxCycles });

    // ── 1. Compile + render. Not a decision: it happens every cycle. ──────
    // The compile is only needed for the facet baseline (connectivity does its
    // own union-wrapped compile, and the renderer works from the source), so
    // skip it when the buffer is already built: after an accepted patch we
    // compiled that exact buffer to verify it, and after a rejected cycle the
    // buffer never changed. That is one full compile per cycle saved on a model
    // whose STL runs to tens of megabytes.
    const compileDir = join(state.agentCompilesDir, `cycle_${pad(cycle)}`);
    if (builtStl === null) {
      mkdirSync(compileDir, { recursive: true });
      try {
        const r = await timeStage("openscad.refine", () => compileScad(state.scad, { outputDir: compileDir }));
        builtStl = r.stlPath;
        state.latestStlPath = r.stlPath;
        state.stlIsStale = false;
      } catch (e) {
        // The buffer we were handed does not build. Nothing downstream helps.
        log(`  compile failed on entry: ${(e as Error).message.slice(0, 200)}`);
        verdict = "error";
        break;
      }
    }

    const viewsDir = join(stepDir, "views");
    mkdirSync(viewsDir, { recursive: true });
    const scadOnDisk = join(viewsDir, "input.scad");
    writeFileSync(scadOnDisk, state.scad, "utf8");
    const rv = await timeStage("blender.refine", () => renderPartsColorViews({
      scadPath: scadOnDisk, outDir: viewsDir,
      views: [...REFINE_VIEWS], size: RENDER_SIZE, samples: 16,
    }));
    if (!rv.ok) {
      log(`  render failed: ${rv.error} — ending refine with what we have`);
      verdict = "error";
      break;
    }
    state.partsColorLegend = rv.legend;
    state.latestViews = rv.views.map((v) => ({ label: `CURRENT — parts-colour ${v.view}`, path: v.path }));
    state.latestViewsScad = state.scad;
    await ensureConnectivity(state);

    // ── 1b. Optional read-only VF 3D diagnosis (Critic entry only) ────────
    let vfHintText = "";
    let vfRes: VfDiagnosisResult | null = null;
    if (opts.vf && builtStl) {
      const vfOutPath = join(stepDir, "vf_diagnosis.json");
      vfRes = await timeStage("vf.diagnose", () => runVfDiagnosis({
        config: opts.vf!,
        partsMetaPath: join(viewsDir, "parts_color_meta.txt"),
        unionStlPath: builtStl!,
        runDir: workspace.rootDir,
        outputJsonPath: vfOutPath,
        log,
      }));
      if (vfRes) {
        const topNames = (vfRes.top_faults ?? []).map((f) => f.module);
        emit("refine.vf.finished", {
          cycle,
          provider: vfRes.provider,
          status: vfRes.status,
          abstained: vfRes.abstained,
          abstainReason: vfRes.abstain_reason,
          injected: vfRes.injected,
          topFaults: topNames,
          timings: vfRes.timings_s ?? null,
        });
        const totalS = vfRes.timings_s?.["total"];
        const durTag = totalS !== undefined ? ` (${totalS}s)` : "";
        if (vfRes.abstained) {
          log(`  vf (${vfRes.field_name ?? vfRes.provider}): abstained (${vfRes.abstain_reason ?? "uncertain"}) — silent skip${durTag}`);
        } else if (vfRes.injected && vfRes.critic_hint_text) {
          vfHintText = vfRes.critic_hint_text;
          log(`  vf (${vfRes.field_name ?? vfRes.provider}): injected read-only Top-${topNames.length} [${topNames.join(", ")}]${durTag}`);
        } else {
          log(`  vf (${vfRes.field_name ?? vfRes.provider}): clean (0 parts above fault threshold)${durTag}`);
        }
      }
    }

    // ── 2. Critic. ────────────────────────────────────────────────────────
    const criticParts: CanonicalPart[] = [
      { kind: "text", text: buildDiagnoseLeadText(state, { fixerHasTools: false }) },
      ...referenceParts,
    ];
    for (const v of state.latestViews) {
      criticParts.push({ kind: "text", text: `${v.label}:` });
      criticParts.push({ kind: "image", data: readFileSync(v.path).toString("base64"), mimeType: "image/png" });
    }
    if (vfHintText) {
      criticParts.push({ kind: "text", text: vfHintText });
    }
    criticParts.push({
      kind: "text",
      text: "=== CURRENT SCAD CODE ===\n" + FENCE + "openscad\n" + state.scad + "\n" + FENCE + "\n\n" +
        "Return ONLY the diagnosis block in the format your system prompt specifies.",
    });

    let diagnosis: string;
    try {
      const r = await timeStage("llm.critic", () => generateWithRetry({
        route, model, system: criticSystem, parts: criticParts,
        label: `critic c${cycle}`, ...(opts.signal ? { signal: opts.signal } : {}),
      }));
      llmCalls += 1;
      diagnosis = r.text.trim();
      writeFileSync(join(stepDir, "diagnosis.txt"), diagnosis, "utf8");
      if (r.reasoning) writeFileSync(join(stepDir, "diagnose_thinking.txt"), r.reasoning, "utf8");
    } catch (e) {
      log(`  critic failed: ${(e as Error).message.slice(0, 200)} — ending refine`);
      break;
    }

    const summaryLine = diagnosis.split("\n").find((l) => /^\s*summary:/i.test(l)) ?? diagnosis.slice(0, 120);
    summary = summaryLine.replace(/^\s*summary:\s*/i, "").trim();
    state.diagnosisHistory.push({ cycle, summary, raw: diagnosis });
    log(`  critic: ${summary.slice(0, 160)}`);

    const known = listTopLevelModules(state.scad);
    const nativeHigh = hasHighIssue(diagnosis);
    const dualConfirmed = (!nativeHigh && opts.vf?.dualConfirmMed)
      ? findVfDualConfirmedIssues({
          diagnosis,
          vfResult: vfRes,
          knownModules: known,
          dualConfirmHistory,
        })
      : [];
    const dualConfirmedModules = [...new Set(dualConfirmed.flatMap((m) => m.confirmedModules))];
    const triggerMode: "critic_high" | "vf_dual_confirm" | "none" =
      nativeHigh ? "critic_high" : (dualConfirmed.length > 0 ? "vf_dual_confirm" : "none");

    emit("refine.critic.finished", {
      cycle,
      hasHigh: nativeHigh,
      dualConfirmed: dualConfirmed.length > 0,
      dualConfirmedModules,
      triggerMode,
      summary: summary.slice(0, 240),
    });

    if (triggerMode === "none") {
      if (opts.vf?.dualConfirmMed && vfRes?.injected && !vfRes.abstained) {
        log(`  no HIGH issues and no eligible VF+Critic dual-confirmed MED issues — finishing`);
      } else {
        log(`  no HIGH issues remain — finishing`);
      }
      verdict = "ok";
      break;
    }

    if (triggerMode === "vf_dual_confirm") {
      log(
        `  vf dual-confirm gate TRIGGERED on [${dualConfirmedModules.join(", ")}] ` +
        `(${dualConfirmed.length} MED issue(s) intersected VF [HIGH] top faults)`,
      );
    }

    // ── 3. Measure what the critic flagged. ───────────────────────────────
    const allFlagged = flaggedModules(diagnosis, known);
    const flagged = triggerMode === "vf_dual_confirm"
      ? [
          ...new Set([
            ...dualConfirmedModules,
            ...dualConfirmed.flatMap((m) => m.issue.modules.filter((n) => known.includes(n))),
            ...allFlagged,
          ]),
        ].slice(0, 8)
      : allFlagged.slice(0, 8);
    const measurements = await timeStage("openscad.measure",
      () => measureModules(state.scad, flagged, join(stepDir, "measure")));
    if (flagged.length) log(`  measured: ${flagged.join(", ")}`);

    // ── 4. Patch, with repair attempts for parse/compile failures. ────────
    const scadBefore = state.scad;
    const facetsBefore = countFacets(builtStl);
    // Never relax the facet regression floor during a dual-confirmed MED pass.
    const removalWanted = triggerMode === "critic_high" && diagnosisAsksForRemoval(diagnosis);
    if (removalWanted) {
      log(`  diagnosis asks for geometry REMOVAL — facet floor relaxed to ` +
          `${(REMOVAL_FACET_RATIO * 100).toFixed(0)}% for this cycle`);
    }
    const dualConfirmFocusText = triggerMode === "vf_dual_confirm"
      ? (
          "=== DUAL-CONFIRMED 3D VF + REVIEWER FOCUS ===\n" +
          "No [HIGH] issue was emitted, but the independent 3D target-shape vector field ([HIGH] 3D deviation) " +
          "and the reviewer ([MED] with concrete FIX) BOTH confirmed geometric discrepancies on:\n" +
          dualConfirmed.map((m) => {
            const vfNote = m.vfFaults
              .map((f) => `${f.module}: mean_3d=${f.mean_residual.toFixed(4)} (~${f.rel_span_pct.toFixed(2)}% span)`)
              .join(", ");
            return `- Issue #${m.issue.index} [${m.confirmedModules.join(", ")}] (VF: ${vfNote})`;
          }).join("\n") +
          "\n\nFix ONLY the highest-priority dual-confirmed [MED] issue above (one issue per cycle). " +
          "Do NOT edit unconfirmed [MED]/[LOW] modules, do NOT emit ADD blocks, and preserve all existing detail " +
          "and part-to-part overlaps. Emit only the patch blocks."
        )
      : "";
    const dualConfirmedSet = new Set(dualConfirmedModules);
    const vfResidualByModule = new Map<string, number>();
    for (const m of dualConfirmed) {
      for (const f of m.vfFaults) vfResidualByModule.set(f.module, f.mean_residual);
    }
    let landed = false;
    let repairNote = "";
    let repeatedRejection = false;

    for (let attempt = 1; attempt <= PATCH_MAX_ATTEMPTS; attempt++) {
      // Ordering is a COST decision, not a stylistic one. Everything stable
      // within the cycle goes first — spec, images, the ~70k-token SCAD, the
      // diagnosis, the measurements — and the one thing that changes between
      // repair attempts (the failure note) goes last. Put the note first and
      // every attempt re-bills the whole prefix; put it last and attempts 2
      // and 3 hit the prompt cache.
      const patchParts: CanonicalPart[] = [
        {
          kind: "text",
          text:
            `=== TEXT SPEC ===\n${workspace.text}\n\n` +
            (state.partsColorLegend
              ? `=== PARTS-COLOUR LEGEND (module → RGB) ===\n${state.partsColorLegend.trim()}\n\n`
              : "") +
            (workspace.hasImage
              ? "The reference image and the current build views follow, then the full "
              : "The target specification and the current build views follow, then the full ") + +
            "SCAD source, then the reviewer's diagnosis.",
        },
        ...referenceParts,
      ];
      for (const v of state.latestViews) {
        patchParts.push({ kind: "text", text: `${v.label}:` });
        patchParts.push({ kind: "image", data: readFileSync(v.path).toString("base64"), mimeType: "image/png" });
      }
      patchParts.push({
        kind: "text",
        text: "=== CURRENT SCAD SOURCE (complete) ===\n" + FENCE + "openscad\n" +
          scadBefore + "\n" + FENCE + "\n",
      });
      patchParts.push({
        kind: "text",
        text:
          `=== REVIEWER DIAGNOSIS (cycle ${cycle}) ===\n${diagnosis}\n\n` +
          (measurements ? measurements + "\n" : ""),
      });
      patchParts.push({
        kind: "text",
        text:
          (repairNote ? `=== YOUR PREVIOUS ATTEMPT FAILED — FIX IT ===\n${repairNote}\n\n` : "") +
          (dualConfirmFocusText || "Fix the highest-severity issue. Emit only the patch blocks."),
      });

      let raw: string;
      try {
        const r = await timeStage("llm.patch", () => generateWithRetry({
          route, model, system: patchSystem, parts: patchParts,
          label: `patch c${cycle}a${attempt}`, ...(opts.signal ? { signal: opts.signal } : {}),
        }));
        llmCalls += 1;
        raw = r.text;
        writeFileSync(join(stepDir, `patch_response_${attempt}.txt`), raw, "utf8");
        if (r.reasoning) writeFileSync(join(stepDir, `patch_thinking_${attempt}.txt`), r.reasoning, "utf8");
      } catch (e) {
        log(`  patch call failed: ${(e as Error).message.slice(0, 160)}`);
        break;
      }

      const reject = (why: string): void => {
        // A rejection identical to the last one means the model re-sent the
        // same patch: re-prompting again asks the same question of the same
        // inputs. Every cycle of the gpt run burned all three attempts this
        // way, the three rejections landing within fourteen triangles.
        if (repairNote && rejectionShape(repairNote) === rejectionShape(why)) {
          repeatedRejection = true;
        }
        repairNote = why;
        emit("refine.patch.rejected", { cycle, attempt, reason: why.slice(0, 240) });
        try {
          writeFileSync(join(stepDir, `patch_rejected_${attempt}.txt`), why, "utf8");
        } catch { /* non-fatal */ }
      };

      if (/^\s*NOCHANGE\s*$/im.test(raw)) {
        log(`  patch declined to edit (NOCHANGE) — finishing`);
        verdict = "ok";
        landed = false;
        cycle = maxCycles; // no more useful work
        break;
      }

      const parsed = parsePatchResponse(raw);
      if (!parsed) {
        reject("Your reply contained no `=== MODULE name ===` or `=== PLACE name ===` block. " +
          "Emit at least one block, in exactly that format.");
        log(`  [patch ${attempt}] unparseable — re-prompting`);
        continue;
      }

      if (triggerMode === "vf_dual_confirm") {
        if (parsed.blocks.some((b) => b.kind === "add")) {
          reject(
            "Dual-confirmed VF+Critic refine passes only repair existing confirmed modules; " +
            `do not emit ADD blocks. Edit existing confirmed module(s): ${dualConfirmedModules.join(", ")}.`,
          );
          log(`  [patch ${attempt}] rejected ADD block in dual-confirm pass — re-prompting`);
          if (repeatedRejection) { log(`  [patch ${attempt}] same rejection as the last attempt — not re-prompting`); break; }
          continue;
        }
        if (!parsed.blocks.some((b) => dualConfirmedSet.has(b.name))) {
          reject(
            `None of your patch blocks touched a dual-confirmed VF+Critic module (${dualConfirmedModules.join(", ")}). ` +
            "Focus your edit on one of the dual-confirmed [MED] issues above.",
          );
          log(`  [patch ${attempt}] missed dual-confirmed module(s) — re-prompting`);
          if (repeatedRejection) { log(`  [patch ${attempt}] same rejection as the last attempt — not re-prompting`); break; }
          continue;
        }
      }

      const applied = applyPatch(scadBefore, parsed);
      if (!applied.ok) {
        reject(applied.error);
        log(`  [patch ${attempt}] rejected:\n${applied.error.split("\n").map((l) => "    " + l).join("\n")}`);
        if (repeatedRejection) { log(`  [patch ${attempt}] same rejection as the last attempt — not re-prompting`); break; }
        continue;
      }

      // Compile the patched buffer. A failure here is the model's to fix, and
      // it gets the compiler's own words.
      const patchDir = join(compileDir, `patch_${attempt}`);
      mkdirSync(patchDir, { recursive: true });   // compileDir may have been skipped
      let stlPath: string;
      try {
        const r = await timeStage("openscad.refine",
          () => compileScad(applied.scad, { outputDir: patchDir }));
        stlPath = r.stlPath;
      } catch (e) {
        reject("After applying your patch, OpenSCAD reported:\n\n" +
          (e as Error).message.slice(0, 2000));
        log(`  [patch ${attempt}] compile failed — re-prompting: ` +
            `${(e as Error).message.split("\n").find((l) => /error/i.test(l))?.slice(0, 160) ?? (e as Error).message.slice(0, 160)}`);
        if (repeatedRejection) { log(`  [patch ${attempt}] same failure as the last attempt — not re-prompting`); break; }
        continue;
      }

      // ── 5. Regression gate. ─────────────────────────────────────────────
      // A patch that compiles can still be a loss: the classic failure is a
      // "simplified" rewrite that fixes the proportion and throws away the
      // detail. Facet count is the cheap, reliable tell.
      const facetsAfter = countFacets(stlPath);
      // A repair the reviewer asked for can legitimately REMOVE geometry, and
      // facet count alone cannot tell that from gutting — so the floor follows
      // the diagnosis's intent.
      const floor = removalWanted ? REMOVAL_FACET_RATIO : MIN_FACET_RATIO;
      if (facetsBefore !== null && facetsAfter !== null && facetsAfter < facetsBefore * floor) {
        reject(
          `Your patch compiled but destroyed detail: the model went from ` +
          `${facetsBefore.toLocaleString()} to ${facetsAfter.toLocaleString()} facets ` +
          `(${(facetsAfter / facetsBefore * 100).toFixed(0)}% — the floor is ` +
          `${(floor * 100).toFixed(0)}%). You rewrote a module more simply ` +
          `than it was. Re-emit the fix carrying over every feature the reviewer did ` +
          `not complain about.`);
        log(`  [patch ${attempt}] facet regression ${facetsBefore} → ${facetsAfter} — reverting`);
        if (repeatedRejection) { log(`  [patch ${attempt}] same rejection as the last attempt — not re-prompting`); break; }
        continue;
      }

      // Accepted.
      state.scad = applied.scad;
      state.lastGoodScad = applied.scad;
      builtStl = stlPath;              // verified compile of the new buffer
      state.latestStlPath = stlPath;
      state.stlIsStale = false;
      state.completedEdits += 1;
      accepted += 1;
      landed = true;
      if (triggerMode === "vf_dual_confirm") {
        const touchedConfirmed = [...new Set(parsed.blocks.map((b) => b.name).filter((n) => dualConfirmedSet.has(n)))];
        for (const mod of touchedConfirmed) {
          const prev = dualConfirmHistory.get(mod);
          const preResidual = vfResidualByModule.get(mod) ?? prev?.lastPreEditResidual ?? 0;
          dualConfirmHistory.set(mod, {
            edits: (prev?.edits ?? 0) + 1,
            lastPreEditResidual: preResidual,
          });
        }
      }
      writeFileSync(join(stepDir, "scad.scad"), applied.scad, "utf8");
      writeFileSync(join(stepDir, "summary.json"), JSON.stringify({
        cycle, accepted: true, touched: applied.touched,
        trigger: triggerMode,
        ...(triggerMode === "vf_dual_confirm" ? { dualConfirmedModules } : {}),
        reason: parsed.reason, attempt,
        facets: { before: facetsBefore, after: facetsAfter },
      }, null, 2), "utf8");
      emit("refine.patch.accepted", {
        cycle, attempt, touched: applied.touched,
        trigger: triggerMode,
        ...(triggerMode === "vf_dual_confirm" ? { dualConfirmedModules } : {}),
        facetsBefore, facetsAfter,
      });
      log(`  [patch ${attempt}] ACCEPTED (${triggerMode}) — ${applied.touched.join(", ")}`);
      if (parsed.reason) log(`      reason: ${parsed.reason.replace(/^reason:\s*/i, "").slice(0, 200)}`);
      break;
    }

    if (landed) barren = 0;
    if (!landed && verdict !== "ok") {
      barren += 1;
      log(`  cycle ${cycle} produced no accepted edit (${barren} in a row)`);
      writeFileSync(join(stepDir, "summary.json"), JSON.stringify({
        cycle, accepted: false, barren, note: repairNote.slice(0, 500),
      }, null, 2), "utf8");
      if (barren >= MAX_BARREN_CYCLES) {
        // The buffer is unchanged, so the next cycle renders the same geometry,
        // gets the same diagnosis and proposes the same patch. Stopping leaves
        // budget unspent, which is strictly better than spending it here.
        log(`  ${barren} consecutive cycles accepted nothing — stopping rather than ` +
            `re-deriving a patch that has already been refused`);
        break;
      }
    }
  }

  // ── Finalize. The buffer is whatever survived; write the deliverables. ──
  // Record the REAL verdict. Mapping everything non-ok to "give_up" would tell
  // the results server and the benchmark that the model declared itself unable
  // to improve, when in fact it simply spent its budget — and that field is
  // what those tools rank on.
  const writeResult = await writeFinalOutputs(workspace, state, {
    verdict,
    summary: `${accepted} accepted edit(s) over ${llmCalls} LLM call(s). ${summary}`,
  }, exportStl);

  log(`\n=== Done ===`);
  log(`  verdict:        ${verdict}`);
  log(`  refine cycles:  ${accepted} accepted / ${maxCycles} budget`);
  log(`  LLM calls:      ${llmCalls}`);
  log(`  outputs:        ${writeResult.scadPath}`);
  emit("refine.finished", { verdict, accepted, llmCalls });

  return {
    ok: verdict === "ok",
    verdict,
    summary,
    outputs: {
      scadPath: writeResult.scadPath,
      ...(writeResult.stlPath !== undefined ? { stlPath: writeResult.stlPath } : {}),
      ...(writeResult.objPath !== undefined ? { objPath: writeResult.objPath } : {}),
      ...(writeResult.previewDir !== undefined ? { previewDir: writeResult.previewDir } : {}),
      trajectoryPath: opts.trajectoryPathOverride ?? "",
      diagnosisPath: writeResult.diagnosisPath,
    },
    steps: accepted,
    toolCalls: llmCalls,
  };
}

/** Binary-STL facet count from its 80-byte header, without parsing the mesh. */
function countFacets(stlPath: string | null): number | null {
  if (!stlPath) return null;
  try {
    const fd = readFileSync(stlPath);
    if (fd.length < 84) return null;
    return fd.readUInt32LE(80);
  } catch { return null; }
}
