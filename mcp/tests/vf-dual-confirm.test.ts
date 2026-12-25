import { expect, test } from "bun:test";
import {
  findVfDualConfirmedIssues,
  hasHighIssue,
  parseDiagnosisIssues,
  type DualConfirmModuleRecord,
} from "../../src/pipeline/refine-direct.ts";
import type { VfDiagnosisResult, VfPartResidual } from "../../src/vf/diagnose.ts";

function makeFault(module: string, mean: number, severity: "high" | "med" | "ok" = "high"): VfPartResidual {
  return {
    module,
    mean_residual: mean,
    p90_residual: mean * 1.4,
    max_residual: mean * 1.8,
    frac_high: severity === "high" ? 0.6 : 0.1,
    rel_span_pct: mean * 50,
    n_samples: 1024,
    severity,
  };
}

function makeVf(topFaults: VfPartResidual[], overrides: Partial<VfDiagnosisResult> = {}): VfDiagnosisResult {
  return {
    schema: 1,
    status: "ok",
    provider: "v739_x",
    field_name: "V739_X",
    target: "fixture",
    abstained: false,
    abstain_reason: null,
    injected: topFaults.length > 0,
    critic_hint_text: topFaults.length > 0 ? "hint" : "",
    registration: { score: 0.03 },
    parts_ranked: topFaults,
    top_faults: topFaults,
    ...overrides,
  };
}

test("parseDiagnosisIssues extracts severity, explicit modules, multi-line FIX, and excludes new-module additions", () => {
  const diag = `SUMMARY: test summary

ISSUES:
1. [MED] [modules: outer_hood, hood_volume] Top view is too oval and touches base_ring.
   FIX: Square the side-to-back transitions and keep flat crown 0.72x width.
2. [MED] [modules: (new:extra_fin) attach_to: base_ring] Missing second fin. FIX: Add a matching fin.
3. [MED] [modules: base_ring] Slightly rounded edge. FIX: none
4. [LOW] [modules: base_ring] Tiny polish. FIX: Sharpen chamfer.`;

  const issues = parseDiagnosisIssues(diag);
  expect(issues.length).toBe(4);
  expect(issues[0]!.severity).toBe("MED");
  expect(issues[0]!.modules).toEqual(["outer_hood", "hood_volume"]);
  expect(issues[0]!.hasActionableFix).toBe(true);
  expect(issues[0]!.isNewModule).toBe(false);

  // (new:...) entries must never attribute attach_to target as a faulted module
  expect(issues[1]!.isNewModule).toBe(true);
  expect(issues[1]!.modules).toEqual([]);

  // No-op FIX is rejected
  expect(issues[2]!.hasActionableFix).toBe(false);
  expect(issues[3]!.severity).toBe("LOW");
});

test("findVfDualConfirmedIssues matches Step 4A real diagnoses accurately and ignores prose-only mentions", () => {
  const cannonKnown = ["pedestal", "crown_table", "front_wheel", "rear_wheel", "projecting_rail", "right_housing"];
  const cannonDiag = `SUMMARY: rail slope and broad plate.

ISSUES:
1. [MED] [modules: projecting_rail] Rail drops too gently near front_wheel. FIX: Increase downward slope from 7 to 13 degrees.
2. [MED] [modules: crown_table] Plate is too wide beneath right_housing. FIX: Reduce outer radius by 9%.
3. [MED] [modules: front_wheel, rear_wheel] Hub ends are solid buttons near projecting_rail. FIX: Add shallow octagonal depression.`;
  const cannonVf = makeVf([
    makeFault("projecting_rail", 0.0441),
    makeFault("crown_table", 0.0303),
    makeFault("right_housing", 0.0270),
  ]);

  expect(hasHighIssue(cannonDiag)).toBe(false);
  const cannonMatches = findVfDualConfirmedIssues({
    diagnosis: cannonDiag,
    vfResult: cannonVf,
    knownModules: cannonKnown,
  });
  // Issue #3 mentions projecting_rail only in prose -> MUST NOT match
  expect(cannonMatches.map((m) => m.issue.index)).toEqual([1, 2]);
  expect(cannonMatches.map((m) => m.confirmedModules)).toEqual([["projecting_rail"], ["crown_table"]]);

  // Basket case: Issue #1 (woven_base) is unconfirmed, Issues #2 & #3 intersect VF top-3
  const basketKnown = ["woven_base", "upright_stakes", "wall_weave", "bound_mouth", "left_carry_loop", "right_carry_loop"];
  const basketDiag = `SUMMARY: base, rim, wall.

ISSUES:
1. [MED] [modules: woven_base, basket_radius_at] Flat foot. FIX: Curve bottom inward.
2. [MED] [modules: lashed_hoop, bound_mouth] Solid twisted lip. FIX: Separate continuous hoop and oblique wraps.
3. [MED] [modules: woven_course, wall_weave] Open slots between courses. FIX: Flatten exposed faces.`;
  const basketVf = makeVf([
    makeFault("left_carry_loop", 0.0237),
    makeFault("bound_mouth", 0.0227),
    makeFault("wall_weave", 0.0202),
  ]);
  const basketMatches = findVfDualConfirmedIssues({
    diagnosis: basketDiag,
    vfResult: basketVf,
    knownModules: basketKnown,
  });
  expect(basketMatches.map((m) => m.issue.index)).toEqual([2, 3]);
  expect(basketMatches.map((m) => m.confirmedModules)).toEqual([["bound_mouth"], ["wall_weave"]]);
});

test("findVfDualConfirmedIssues never fires on abstained, clean, non-high VF, missing FIX, or new-module requests", () => {
  const diag = `ISSUES:
1. [MED] [modules: saucer] Ridge profile off. FIX: Taper outer wing relief.
2. [MED] [modules: (new:lid) attach_to: saucer] Missing lid. FIX: Add a matching lid.
3. [LOW] [modules: cup] Minor sheen. FIX: Adjust radius.`;
  const known = ["saucer", "cup"];

  // Abstained VF -> empty
  expect(findVfDualConfirmedIssues({
    diagnosis: diag,
    vfResult: makeVf([makeFault("saucer", 0.02)], { status: "abstained", abstained: true, injected: false }),
    knownModules: known,
  })).toEqual([]);

  // Clean VF (not injected) -> empty
  expect(findVfDualConfirmedIssues({
    diagnosis: diag,
    vfResult: makeVf([], { injected: false }),
    knownModules: known,
  })).toEqual([]);

  // VF severity only "med" (not high) -> empty
  expect(findVfDualConfirmedIssues({
    diagnosis: diag,
    vfResult: makeVf([makeFault("saucer", 0.006, "med")]),
    knownModules: known,
  })).toEqual([]);

  // (new:lid) attach_to: saucer does NOT match; only issue #1 matches
  const okMatches = findVfDualConfirmedIssues({
    diagnosis: diag,
    vfResult: makeVf([makeFault("saucer", 0.0168), makeFault("cup", 0.0150)]),
    knownModules: known,
  });
  expect(okMatches.map((m) => m.issue.index)).toEqual([1]);
  expect(okMatches[0]!.confirmedModules).toEqual(["saucer"]);
});

test("findVfDualConfirmedIssues enforces convergence improvement and per-module edit ceiling", () => {
  const diag = `ISSUES:
1. [MED] [modules: saucer] Still slightly tall ridge. FIX: Lower ridge by 0.3 mm.`;
  const known = ["saucer", "cup"];

  // After 1st edit from 0.020 -> 0.019 (only 5% drop < 10% threshold): stops
  const stalled = new Map<string, DualConfirmModuleRecord>([
    ["saucer", { edits: 1, lastPreEditResidual: 0.020 }],
  ]);
  expect(findVfDualConfirmedIssues({
    diagnosis: diag,
    vfResult: makeVf([makeFault("saucer", 0.019)]),
    knownModules: known,
    dualConfirmHistory: stalled,
  })).toEqual([]);

  // After 1st edit from 0.020 -> 0.015 (25% drop >= 10% threshold): allows 2nd pass
  const improving = new Map<string, DualConfirmModuleRecord>([
    ["saucer", { edits: 1, lastPreEditResidual: 0.020 }],
  ]);
  expect(findVfDualConfirmedIssues({
    diagnosis: diag,
    vfResult: makeVf([makeFault("saucer", 0.015)]),
    knownModules: known,
    dualConfirmHistory: improving,
  }).length).toBe(1);

  // After 2 edits: hard cap reached even if residual improved
  const capped = new Map<string, DualConfirmModuleRecord>([
    ["saucer", { edits: 2, lastPreEditResidual: 0.015 }],
  ]);
  expect(findVfDualConfirmedIssues({
    diagnosis: diag,
    vfResult: makeVf([makeFault("saucer", 0.010)]),
    knownModules: known,
    dualConfirmHistory: capped,
  })).toEqual([]);
});
