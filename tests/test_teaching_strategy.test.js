"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const {createTeachingStrategyControl, createTeachingStrategySwitchController, isValidTeachingStrategy, resolveTeachingStrategy} = require("../frontend/teaching-strategy.js");
function session(strategy, id=1) { return {id, teaching_strategy:strategy, interaction_mode:"receive_teaching"}; }
function valid(value) { return !!value && Number.isInteger(value.id); }
test("strict strategies and legacy default", () => {
  for (const value of ["baseline","a","b","ab"]) assert.equal(isValidTeachingStrategy(value),true);
  for (const value of ["A","a+b","a\n",null,1,{}]) assert.equal(isValidTeachingStrategy(value),false);
  assert.equal(resolveTeachingStrategy(undefined),"baseline");
  assert.equal(resolveTeachingStrategy(null),null);
});
test("confirmed patch requires matching identity and desired strategy", async () => {
  let reads=0;
  const c=createTeachingStrategySwitchController({validateSession:valid,patchSwitch:async()=>({session:session("ab")}),fetchSession:async()=>{reads++;}});
  assert.equal((await c.apply(1,"ab")).session.teaching_strategy,"ab");
  assert.equal(reads,0);
});
test("lost write response is reconciled without repeating patch", async () => {
  let patches=0;
  const c=createTeachingStrategySwitchController({validateSession:valid,patchSwitch:async()=>{patches++;throw Error("lost");},fetchSession:async()=>session("a")});
  assert.equal((await c.apply(1,"a")).kind,"confirmed");
  assert.equal(patches,1);
});
test("unconfirmed write remains uncertain and Recheck performs no new write", async () => {
  let patches=0, readable=false;
  const c=createTeachingStrategySwitchController({validateSession:valid,patchSwitch:async()=>{patches++;throw Error();},fetchSession:async()=>{if(!readable)throw Error();return session("b");}});
  assert.equal((await c.apply(1,"b")).kind,"uncertain");
  readable=true;
  assert.equal((await c.recheck(1)).session.teaching_strategy,"b");
  assert.equal(patches,1);
});
test("wrong-session and invalid strategy responses cannot confirm a switch", async () => {
  const c=createTeachingStrategySwitchController({validateSession:valid,patchSwitch:async()=>({session:session("a",2)}),fetchSession:async()=>session("wrong")});
  assert.equal((await c.apply(1,"a")).kind,"uncertain");
});
test("server state is authoritative when requested strategy was not applied", async () => {
  const c=createTeachingStrategySwitchController({validateSession:valid,patchSwitch:async()=>({session:session("b")}),fetchSession:async()=>session("b")});
  assert.equal((await c.apply(1,"ab")).session.teaching_strategy,"b");
});

test("fixed A+B hides the selector but keeps its badge visible", async (t) => {
  const previousDocument = global.document;
  global.document = {createElement: () => makeElement()};
  t.after(() => {
    if (previousDocument === undefined) delete global.document;
    else global.document = previousDocument;
  });

  const elements = {
    bar: makeElement(), select: makeElement(), apply: makeElement(),
    status: makeElement(), badge: makeElement(),
  };
  let current = session("ab");
  current.teaching_strategy_switchable = false;
  let patches = 0;
  const control = createTeachingStrategyControl({
    ...elements,
    getSession: () => current,
    getBusy: () => false,
    setBusy: () => {}, setUncertain: () => {}, onSession: () => {},
    patchSwitch: async () => { patches++; throw Error("must not patch"); },
    fetchSession: async () => current,
    validateSession: valid,
  });

  assert.deepEqual(elements.select.children.map(option => option.value), ["a", "b", "ab"]);
  control.render();
  assert.equal(elements.bar.hidden,true);
  assert.equal(elements.badge.hidden,false);
  assert.equal(elements.badge.textContent,"A+B — Inference and questions");
  await elements.apply.listeners.click();
  assert.equal(patches,0);

  current = session("b");
  current.teaching_strategy_switchable = true;
  control.render();
  assert.equal(elements.bar.hidden,false);
  assert.equal(elements.badge.hidden,false);
  assert.equal(elements.badge.textContent,"B — Ask for teaching");

  current.interaction_mode = "corrective";
  current.teaching_strategy_switchable = false;
  control.render();
  assert.equal(elements.bar.hidden,true);
  assert.equal(elements.badge.hidden,true);

  current = null;
  control.render();
  assert.equal(elements.bar.hidden,true);
  assert.equal(elements.badge.hidden,true);
});

function makeElement() {
  return {
    hidden: false, textContent: "", value: "", disabled: false,
    listeners: Object.create(null),
    children: [],
    appendChild: function (child) { this.children.push(child); },
    addEventListener: function (name, listener) { this.listeners[name] = listener; },
  };
}
