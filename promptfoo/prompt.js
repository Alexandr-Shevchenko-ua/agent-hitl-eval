// Chat prompt identical to router.build_agent_prompt(): both strings are pre-rendered per task
// by `agent-hitl promptfoo-export` into tests.json, so Promptfoo and the Python harness send the
// same bytes to the model.
module.exports = async function ({ vars }) {
  return [
    { role: 'system', content: vars.system_prompt },
    { role: 'user', content: vars.user_prompt },
  ];
};
