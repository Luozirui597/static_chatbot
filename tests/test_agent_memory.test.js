const {test} = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

async function controls(settings = {}, api = true) {
  const elements = {};
  const document = {getElementById(id) {
    return elements[id] ||= {
      querySelector() { return {}; },
      replaceChildren(first) { this.value = first?.value || ""; },
      addEventListener(type, fn) { this[type] = fn; },
    };
  }};
  const make = new Function("document", "Option",
    fs.readFileSync(path.join(__dirname, "../frontend/agent-memory.js"), "utf8") +
    "\nreturn createAgentMemoryControls;")(document, class Option {
      constructor(name, id) { this.value = String(id); }
    });
  const ui = make({
    request: async () => ({json: () => ({
      agents: [{id: 1, name: "Learner 1"}], can_manage: true, ...settings,
    })}),
    isAPI: () => api,
  });
  await ui.load();
  ui.setBusy(false);
  return {ui, elements};
}

test("the new chat draft never reassigns an open chat", async () => {
  const {ui, elements} = await controls();
  assert.deepEqual(ui.assignment(), {memory_mode: "agent", agent_id: 1});
  const chat = {id: 1, memory_mode: "agent", agent_id: 2, agent_name: "Blue"};
  ui.showCurrent(chat);
  assert.equal(ui.assignment().agent_id, 2);
  elements.memoryMode.value = "disabled";
  elements.memoryMode.change();
  ui.showCurrent(chat);
  assert.equal(elements.memoryBadge.textContent, "Agent · Blue");
  assert.deepEqual(ui.assignment(), {memory_mode: "disabled"});
});

test("locked experiments still create chats for the assigned learner after viewing another", async () => {
  const {ui, elements} = await controls({locked_mode: "agent", locked_agent_id: 1, can_manage: false});
  ui.showCurrent({id: 9, memory_mode: "agent", agent_id: 2, agent_name: "Blue"});
  assert.equal(elements.agentSelect.disabled, true);
  assert.equal(elements.agentActions.hidden, true);
  assert.equal(elements.memoryMode.disabled, true);
  assert.match(elements.memoryBadge.textContent, /Read only/);
  assert.deepEqual(ui.assignment(), {memory_mode: "agent", agent_id: 1});
});

test("non-API profiles start session-only", async () => {
  const {ui, elements} = await controls({}, false);
  assert.deepEqual(ui.assignment(), {memory_mode: "session"});
  assert.equal(elements.agentControls.hidden, true);
});
