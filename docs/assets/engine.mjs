export const ACTIONS = [
  { key: 'defer', label: 'Defer to next review' },
  { key: 'inspect', label: 'Targeted inspection' },
  { key: 'preventive', label: 'Preventive maintenance' },
  { key: 'replace', label: 'Immediate replacement' },
];

export const SCENARIOS = {
  stable: { health: 0.92, degradation: 0.12, anomaly: 0.08, failureCost: 100, downtimeCost: 30, inspectionCost: 8, preventiveCost: 25, replacementCost: 55 },
  degrading: { health: 0.58, degradation: 0.48, anomaly: 0.35, failureCost: 100, downtimeCost: 30, inspectionCost: 8, preventiveCost: 25, replacementCost: 55 },
  critical: { health: 0.18, degradation: 0.9, anomaly: 0.9, failureCost: 120, downtimeCost: 45, inspectionCost: 10, preventiveCost: 58, replacementCost: 38 },
};

function clamp(value, lower = 0, upper = 1) {
  return Math.min(upper, Math.max(lower, value));
}

function finiteNonNegative(value, name) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed) || parsed < 0) throw new Error(`${name} must be a non-negative number.`);
  return parsed;
}

export function evaluateDecision(input) {
  const health = clamp(Number(input.health));
  const degradation = clamp(Number(input.degradation));
  const anomaly = clamp(Number(input.anomaly));
  const failureCost = finiteNonNegative(input.failureCost, 'Failure cost');
  const downtimeCost = finiteNonNegative(input.downtimeCost, 'Downtime cost');
  const inspectionCost = finiteNonNegative(input.inspectionCost, 'Inspection cost');
  const preventiveCost = finiteNonNegative(input.preventiveCost, 'Preventive cost');
  const replacementCost = finiteNonNegative(input.replacementCost, 'Replacement cost');

  const risk = clamp(0.55 * (1 - health) + 0.25 * degradation + 0.20 * anomaly);
  const costs = {
    defer: risk * failureCost + degradation * downtimeCost,
    inspect: inspectionCost + 0.55 * risk * failureCost + 0.22 * degradation * downtimeCost,
    preventive: preventiveCost + 0.12 * risk * failureCost + 0.12 * downtimeCost,
    replace: replacementCost + 0.03 * risk * failureCost + 0.05 * downtimeCost,
  };

  const ranked = ACTIONS.map((action) => ({ ...action, cost: costs[action.key] })).sort((a, b) => a.cost - b.cost);
  const recommendation = ranked[0];
  const savings = ranked.length > 1 ? ranked[1].cost - ranked[0].cost : 0;
  const riskBand = risk >= 0.7 ? 'critical' : risk >= 0.4 ? 'elevated' : risk >= 0.2 ? 'watch' : 'low';
  const explanations = {
    defer: 'Deferral has the lowest current expected burden because estimated failure exposure remains below the cost of an intervention.',
    inspect: 'Targeted inspection buys information and reduces residual exposure without immediately committing to a larger intervention.',
    preventive: 'Preventive maintenance absorbs a planned intervention cost while reducing residual failure exposure enough to outperform inspection and deferral.',
    replace: 'Replacement is preferred because severe condition evidence and failure exposure outweigh the higher immediate replacement cost.',
  };

  return { risk, riskBand, costs, ranked, recommendation, savings, explanation: explanations[recommendation.key] };
}
