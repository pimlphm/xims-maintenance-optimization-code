import { ACTIONS, SCENARIOS, evaluateDecision } from './engine.mjs';

const ids = ['health', 'degradation', 'anomaly', 'failureCost', 'downtimeCost', 'inspectionCost', 'preventiveCost', 'replacementCost'];
const elements = Object.fromEntries([...ids, 'healthValue', 'degradationValue', 'anomalyValue', 'recommendationTitle', 'recommendationReason', 'riskValue', 'riskBand', 'savingsBadge', 'costChart', 'ledgerBody', 'explanationText', 'resetButton', 'criticalHero'].map((id) => [id, document.getElementById(id)]));

function readInput() {
  return Object.fromEntries(ids.map((id) => [id, Number(elements[id].value)]));
}

function formatCost(value) {
  return Number(value).toLocaleString(undefined, { minimumFractionDigits: 1, maximumFractionDigits: 1 });
}

function drawChart(result) {
  const canvas = elements.costChart;
  const width = canvas.clientWidth || 620;
  const height = 330;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const context = canvas.getContext('2d');
  context.scale(ratio, ratio);
  context.clearRect(0, 0, width, height);

  const left = Math.min(152, Math.max(108, width * 0.25));
  const right = 45;
  const top = 28;
  const rowHeight = 67;
  const maxCost = Math.max(...ACTIONS.map((action) => result.costs[action.key]), 1);
  context.font = '12px ui-sans-serif, system-ui, sans-serif';

  ACTIONS.forEach((action, index) => {
    const cost = result.costs[action.key];
    const y = top + index * rowHeight;
    const barWidth = ((width - left - right) * cost) / maxCost;
    const selected = action.key === result.recommendation.key;
    context.fillStyle = '#91a08d';
    context.fillText(action.label, 4, y + 22);
    context.fillStyle = 'rgba(213, 224, 186, .08)';
    context.fillRect(left, y, width - left - right, 34);
    context.fillStyle = selected ? '#d5e89c' : '#6d876c';
    context.fillRect(left, y, Math.max(2, barWidth), 34);
    context.fillStyle = selected ? '#1b2115' : '#e7ebdc';
    context.font = selected ? '700 12px ui-monospace, monospace' : '12px ui-monospace, monospace';
    const labelX = Math.min(width - right - 44, left + Math.max(8, barWidth - 43));
    context.fillText(formatCost(cost), labelX, y + 22);
    context.font = '12px ui-sans-serif, system-ui, sans-serif';
  });
}

function render() {
  try {
    elements.healthValue.textContent = Number(elements.health.value).toFixed(2);
    elements.degradationValue.textContent = Number(elements.degradation.value).toFixed(2);
    elements.anomalyValue.textContent = Number(elements.anomaly.value).toFixed(2);
    const result = evaluateDecision(readInput());
    elements.recommendationTitle.textContent = result.recommendation.label;
    elements.recommendationReason.textContent = `Expected cost ${formatCost(result.recommendation.cost)} under the current transparent ledger.`;
    elements.riskValue.textContent = result.risk.toFixed(2);
    elements.riskBand.textContent = result.riskBand;
    elements.riskBand.dataset.band = result.riskBand;
    elements.savingsBadge.textContent = `Save ${formatCost(result.savings)} vs next best`;
    elements.explanationText.textContent = result.explanation;

    elements.ledgerBody.replaceChildren(...ACTIONS.map((action) => {
      const row = document.createElement('tr');
      if (action.key === result.recommendation.key) row.className = 'selected-row';
      const actionCell = document.createElement('td'); actionCell.textContent = action.label;
      const costCell = document.createElement('td'); costCell.textContent = formatCost(result.costs[action.key]);
      const statusCell = document.createElement('td');
      const badge = document.createElement('span'); badge.className = 'table-status'; badge.textContent = action.key === result.recommendation.key ? 'Preferred' : 'Alternative';
      statusCell.append(badge); row.append(actionCell, costCell, statusCell); return row;
    }));
    drawChart(result);
  } catch (error) {
    elements.recommendationTitle.textContent = 'Check input values';
    elements.recommendationReason.textContent = error.message;
  }
}

function applyScenario(name, scroll = false) {
  const scenario = SCENARIOS[name];
  ids.forEach((id) => { elements[id].value = scenario[id]; });
  document.querySelectorAll('[data-scenario]').forEach((button) => button.classList.toggle('active', button.dataset.scenario === name));
  render();
  if (scroll) document.getElementById('sandbox').scrollIntoView({ behavior: 'smooth' });
}

ids.forEach((id) => elements[id].addEventListener('input', render));
document.querySelectorAll('[data-scenario]').forEach((button) => button.addEventListener('click', () => applyScenario(button.dataset.scenario)));
elements.resetButton.addEventListener('click', () => applyScenario('degrading'));
elements.criticalHero.addEventListener('click', () => applyScenario('critical', true));
window.addEventListener('resize', () => window.requestAnimationFrame(render));
applyScenario('degrading');
