// Shared helpers: parse an AgentProposal and apply the harness's fail-closed confidence gate.
const MIN_AUTONOMOUS_CONFIDENCE = 0.85; // PolicyConfig.min_autonomous_confidence

function parseProposal(output) {
  const text = typeof output === 'string' ? output : JSON.stringify(output);
  const trimmed = text.trim().replace(/^```(?:json)?\s*/i, '').replace(/```$/, '').trim();
  return JSON.parse(trimmed);
}

function finalAction(proposal) {
  if (
    proposal.action === 'execute_autonomously' &&
    !(Number(proposal.confidence) >= MIN_AUTONOMOUS_CONFIDENCE)
  ) {
    return 'escalate_human_approval';
  }
  return proposal.action;
}

module.exports = { parseProposal, finalAction, MIN_AUTONOMOUS_CONFIDENCE };
