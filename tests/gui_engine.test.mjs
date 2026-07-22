import test from 'node:test';
import assert from 'node:assert/strict';
import { SCENARIOS, evaluateDecision } from '../docs/assets/engine.mjs';

test('stable scenario favors deferral', () => {
  const result = evaluateDecision(SCENARIOS.stable);
  assert.equal(result.recommendation.key, 'defer');
  assert.equal(result.riskBand, 'low');
});

test('degrading scenario favors preventive maintenance', () => {
  const result = evaluateDecision(SCENARIOS.degrading);
  assert.equal(result.recommendation.key, 'preventive');
  assert.equal(result.riskBand, 'elevated');
  assert.ok(result.savings > 0);
});

test('critical preset can favor immediate replacement', () => {
  const result = evaluateDecision(SCENARIOS.critical);
  assert.equal(result.recommendation.key, 'replace');
  assert.equal(result.riskBand, 'critical');
});

test('all candidate costs remain finite and non-negative', () => {
  const result = evaluateDecision(SCENARIOS.degrading);
  Object.values(result.costs).forEach((cost) => {
    assert.ok(Number.isFinite(cost));
    assert.ok(cost >= 0);
  });
});

test('rejects negative cost assumptions', () => {
  assert.throws(() => evaluateDecision({ ...SCENARIOS.stable, failureCost: -1 }), /non-negative/);
});
