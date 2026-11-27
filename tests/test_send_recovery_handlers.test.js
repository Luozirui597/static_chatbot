/**
 * Execute the real app.js send-failure handlers in a small VM harness.
 * These tests intentionally do not inspect source strings: the functions
 * under test are read from app.js and executed, with only browser I/O stubbed.
 */

const { describe, it, beforeEach } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const ROOT = path.resolve(__dirname, "..");
const appSource = fs.readFileSync(path.join(ROOT, "frontend", "app.js"), "utf8");
const { findSentMessages } = require(
  path.join(ROOT, "frontend", "network-recovery.js"));

function extractFunction(name) {
  const asyncMarker = "async function " + name + "(";
  const syncMarker = "function " + name + "(";
  const asyncStart = appSource.indexOf(asyncMarker);
  const syncStart = appSource.indexOf(syncMarker);
  const start = asyncStart >= 0 ? asyncStart : syncStart;
  if (start < 0) throw new Error("missing function " + name);
  let i = appSource.indexOf("{", start);
  let depth = 0;
  let quote = null;
  let lineComment = false;
  let blockComment = false;
  let escaped = false;
  for (; i < appSource.length; i += 1) {
    const ch = appSource[i];
    const next = appSource[i + 1];
    if (lineComment) {
      if (ch === "\n") lineComment = false;
      continue;
    }
    if (blockComment) {
      if (ch === "*" && next === "/") { blockComment = false; i += 1; }
      continue;
    }
    if (quote) {
      if (escaped) { escaped = false; continue; }
      if (ch === "\\") { escaped = true; continue; }
      if (ch === quote) quote = null;
      continue;
    }
    if (ch === "/" && next === "/") { lineComment = true; i += 1; continue; }
    if (ch === "/" && next === "*") { blockComment = true; i += 1; continue; }
    if (ch === "'" || ch === '"' || ch === "`") { quote = ch; continue; }
    if (ch === "{") depth += 1;
    if (ch === "}") {
      depth -= 1;
      if (depth === 0) return appSource.slice(start, i + 1);
    }
  }
  throw new Error("unterminated function " + name);
}

function buildHarness() {
  const context = {
    ApiError: class ApiError extends Error {
      constructor(status, message, code) {
        super(message);
        this.status = status;
        this.code = code || null;
      }
    },
    findSentMessages,
    currentSessionId: 7,
    sessionLastMessageId: {},
    sessionLastMessageBoundaryKnown: {},
    sessionSendBlocks: {},
    sessionSwitchUncertain: {},
    sessionHasMessages: {},
    profileSwitchStatusBySession: {},
    interactionModeStatusBySession: {},
    interactionModeUncertainBySession: {},
    uncertainSendRecoveryBySession: Object.create(null),
    uncertainSendRecoveryGeneration: 0,
    inputEditGeneration: 0,
    UNCERTAIN_REPLY_PENDING_TEXT: "消息已保存，回复状态尚未确定",
    inputEl: { value: "draft", style: { height: "20px" } },
    recheckSendBtn: { hidden: true, disabled: false, textContent: "" },
    sessionLoadRequestId: 0,
    sessionHistoryRequestGeneration: 0,
    sessionHistoryRequestBySession: Object.create(null),
    sessions: [{ id: 7 }, { id: 8 }],
    lastStatus: null,
    rendered: null,
    historyStates: {},
    refreshCount: 0,
    fetchCount: 0,
    postCount: 0,
    compatibilityRefreshes: [],
    fetchMode: "list",
    messages: [],
    deferredResolve: null,
    deferredResolves: [],
    deferredRejects: [],
    async fetchMessages() {
      context.fetchCount += 1;
      if (context.fetchMode === "throw") throw new Error("network down");
      if (context.fetchMode === "defer") {
        return new Promise(function (resolve, reject) {
          context.deferredResolve = resolve;
          context.deferredResolves.push(resolve);
          context.deferredRejects.push(reject);
        });
      }
      return context.messages;
    },
    async sendSessionMessageRequest() {
      context.postCount += 1;
      throw new Error("unexpected POST");
    },
    isValidMessageList(list) { return Array.isArray(list); },
    setHistoryState(id, value) { context.historyStates[id] = value; },
    showStatus(text, isError) {
      context.lastStatus = { text: text, isError: isError === true };
    },
    clearStatus() { context.lastStatus = null; },
    renderMessages(messages) { context.rendered = messages; },
    renderEmptyChat() { context.rendered = []; },
    clearMessages() { context.rendered = null; },
    clearReviewSessionState() {},
    renderSessionListOrError() {},
    scrollMessagesToBottom() {},
    syncCurrentSessionUI() {},
    async refreshSessions() { context.refreshCount += 1; },
    async refreshOneSessionCompatibility(id) {
      context.compatibilityRefreshes.push(id);
    },
    async fetchAndValidateOneSession() { return { status: "failed" }; },
  };
  vm.createContext(context);
  const names = [
    "handleSendFailure", "handleUncertainSendOutcome", "inspectUncertainSend",
    "syncUncertainSendRecoveryControl", "beginSessionHistoryRequest",
    "isLatestSessionHistoryRequest", "invalidateUncertainSendRead",
    "clearUncertainSendRecovery", "reconcileUncertainSendHistoryFailure",
    "isSupersededSessionHistory", "advancesSessionHistory",
    "restoreUncertainSendAfterStaleHistory", "inspectUncertainSendHistory",
    "clearInitialUncertainSendDraft", "updateUncertainSendHistory",
    "findSessionInList", "refreshRecoveredSessionTitle", "applyUncertainSendOutcome",
    "runUncertainSendRecovery",
    "recheckUncertainSend", "loadMessages", "removeSessionLocally",
  ];
  vm.runInContext(names.map(extractFunction).join("\n\n"), context);
  return context;
}

function reset(harness, options) {
  const opts = options || {};
  harness.currentSessionId = opts.currentSessionId || 7;
  harness.sessionHistoryRequestGeneration = 0;
  harness.sessionHistoryRequestBySession = Object.create(null);
  harness.sessionLastMessageId = {};
  harness.sessionLastMessageBoundaryKnown = {};
  harness.sessionLastMessageId[7] = opts.boundary === undefined ? 5 : opts.boundary;
  harness.sessionLastMessageBoundaryKnown[7] = opts.known !== false;
  harness.inputEl.value = opts.inputValue || "draft";
  harness.inputEl.style.height = "20px";
  harness.inputEditGeneration = 0;
  harness.uncertainSendRecoveryGeneration = 0;
  harness.uncertainSendRecoveryBySession = Object.create(null);
  harness.recheckSendBtn = { hidden: true, disabled: false, textContent: "" };
  harness.lastStatus = null;
  harness.rendered = null;
  harness.historyStates = {};
  harness.refreshCount = 0;
  harness.fetchCount = 0;
  harness.postCount = 0;
  harness.fetchMode = opts.fetchMode || "list";
  harness.messages = opts.messages || [];
  harness.compatibilityRefreshes = [];
  harness.deferredResolve = null;
  harness.deferredResolves = [];
  harness.deferredRejects = [];
}

function failUncertain(h, status) {
  return h.handleSendFailure(
    new h.ApiError(status, "boom"), 7, "hello", 5, true,
    { value: "hello", generation: 0 },
  );
}

describe("real send-failure recovery handlers", function () {
  let h;
  beforeEach(function () { h = buildHarness(); });

  it("500 with only the new user message stays pending and clears an untouched original", async function () {
    reset(h, { inputValue: "hello", messages: [
      { id: 6, role: "user", content: "hello" },
      { id: 7, role: "user", content: "next" },
    ] });
    await failUncertain(h, 500);
    assert.equal(h.fetchCount, 1);
    assert.equal(h.historyStates[7], true);
    assert.equal(h.inputEl.value, "");
    assert.equal(h.lastStatus.text, "消息已保存，回复状态尚未确定");
    assert.equal(h.recheckSendBtn.hidden, false);
    assert.equal(h.postCount, 0);
  });

  it("500 with user+assistant renders success and clears only the sending draft", async function () {
    reset(h, { inputValue: "hello", messages: [
      { id: 6, role: "user", content: "hello" },
      { id: 7, role: "assistant", content: "answer" },
    ] });
    await failUncertain(h, 500);
    assert.equal(h.fetchCount, 1);
    assert.equal(h.inputEl.value, "");
    assert.equal(h.rendered.length, 2);
  });

  it("500 query failure keeps the input and reports uncertainty", async function () {
    reset(h, { fetchMode: "throw", messages: [] });
    await h.handleSendFailure(new h.ApiError(500, "boom"), 7, "hello", 5, true);
    assert.equal(h.inputEl.value, "draft");
    assert.match(h.lastStatus.text, /uncertain/i);
  });

  it("500 with an unknown boundary refuses to fetch or clear", async function () {
    reset(h, { known: false, messages: [
      { id: 6, role: "user", content: "hello" },
      { id: 7, role: "assistant", content: "answer" },
    ] });
    await h.handleSendFailure(new h.ApiError(500, "boom"), 7, "hello", 5, false);
    assert.equal(h.fetchCount, 0);
    assert.equal(h.inputEl.value, "draft");
    assert.match(h.lastStatus.text, /uncertain/i);
  });

  it("500 with multiple identical candidates keeps the input", async function () {
    reset(h, { messages: [
      { id: 6, role: "user", content: "hello" },
      { id: 8, role: "user", content: "hello" },
    ] });
    await h.handleSendFailure(new h.ApiError(500, "boom"), 7, "hello", 5, true);
    assert.equal(h.inputEl.value, "draft");
    assert.match(h.lastStatus.text, /uncertain/i);
  });

  it("switching sessions during the recovery query protects the new draft", async function () {
    reset(h, { inputValue: "hello", fetchMode: "defer", messages: [
      { id: 6, role: "user", content: "hello" },
      { id: 7, role: "assistant", content: "answer" },
    ] });
    const pending = failUncertain(h, 500);
    h.currentSessionId = 8;
    h.inputEl.value = "new session draft";
    h.deferredResolve(h.messages);
    await pending;
    assert.equal(h.inputEl.value, "new session draft");
    assert.equal(h.rendered, null);
    assert.equal(h.sessionLastMessageBoundaryKnown[7], true);
  });

  it("next user's assistant is not treated as this send's reply", async function () {
    reset(h, { inputValue: "hello", messages: [
      { id: 6, role: "user", content: "hello" },
      { id: 7, role: "user", content: "later" },
      { id: 8, role: "assistant", content: "later answer" },
    ] });
    await failUncertain(h, 500);
    assert.equal(h.inputEl.value, "");
    assert.equal(h.lastStatus.text, "消息已保存，回复状态尚未确定");
    assert.equal(h.historyStates[7], true);
  });

  it("preserves 404/422 as confirmed-not-saved", async function () {
    for (const status of [404, 422]) {
      reset(h, { messages: [] });
      await h.handleSendFailure(new h.ApiError(status, "no"), 7, "hello", 5, true);
      assert.equal(h.fetchCount, 0);
      assert.equal(h.inputEl.value, "draft");
    }
  });

  it("preserves 409/503 compatibility branches", async function () {
    for (const status of [409, 503]) {
      reset(h, { messages: [] });
      await h.handleSendFailure(new h.ApiError(status, "conflict"), 7, "hello", 5, true);
      assert.equal(h.fetchCount, 0);
      assert.deepEqual(h.compatibilityRefreshes, [7]);
      assert.equal(h.inputEl.value, "draft");
    }
  });

  it("preserves 502/504 as saved and clears only when still current", async function () {
    reset(h, { messages: [] });
    await h.handleSendFailure(new h.ApiError(502, "bad gateway"), 7, "hello", 5, true);
    assert.equal(h.inputEl.value, "");
    assert.equal(h.historyStates[7], true);

    reset(h, { currentSessionId: 8, messages: [] });
    h.inputEl.value = "other draft";
    await h.handleSendFailure(new h.ApiError(504, "timeout"), 7, "hello", 5, true);
    assert.equal(h.inputEl.value, "other draft");
  });

  it("user_saved on a different session does not clear the current draft", async function () {
    reset(h, { currentSessionId: 8, messages: [
      { id: 6, role: "user", content: "hello" },
      { id: 7, role: "user", content: "later" },
    ] });
    h.inputEl.value = "other draft";
    await failUncertain(h, 500);
    assert.equal(h.inputEl.value, "other draft");
    assert.equal(h.historyStates[7], true);
    assert.equal(h.lastStatus, null);
  });

  it("network status 0 uses the same conservative inspection", async function () {
    reset(h, { inputValue: "hello", messages: [
      { id: 6, role: "user", content: "hello" },
      { id: 7, role: "assistant", content: "answer" },
    ] });
    await h.handleSendFailure(
      new Error("network"), 7, "hello", 5, true,
      { value: "hello", generation: 0 },
    );
    assert.equal(h.inputEl.value, "");
    assert.equal(h.rendered.length, 2);
  });

  it("first confirmation preserves an edit even when the same text is retyped", async function () {
    reset(h, { inputValue: "hello", fetchMode: "defer" });
    const pending = failUncertain(h, 500);
    h.inputEl.value = "edited";
    h.inputEditGeneration += 1;
    h.inputEl.value = "hello";
    h.inputEditGeneration += 1;
    h.deferredResolve([{ id: 6, role: "user", content: "hello" }]);
    await pending;
    assert.equal(h.inputEl.value, "hello");
    assert.equal(h.lastStatus.text, "消息已保存，回复状态尚未确定");
  });

  it("readonly recheck renders a late reply without clearing retyped input or POSTing", async function () {
    reset(h, { inputValue: "hello", messages: [
      { id: 6, role: "user", content: "hello" },
    ] });
    await failUncertain(h, 500);
    const recovery = h.uncertainSendRecoveryBySession[7];
    h.inputEl.value = "hello";
    h.inputEditGeneration += 1;
    h.messages = [
      { id: 6, role: "user", content: "hello" },
      { id: 7, role: "assistant", content: "late answer" },
    ];
    await h.recheckUncertainSend(7, recovery.id);
    assert.equal(h.inputEl.value, "hello");
    assert.equal(h.rendered.length, 2);
    assert.equal(h.lastStatus, null);
    assert.equal(h.recheckSendBtn.hidden, true);
    assert.equal(h.postCount, 0);
  });

  it("failed and ambiguous rechecks remain pending and non-destructive", async function () {
    reset(h, { inputValue: "hello", messages: [
      { id: 6, role: "user", content: "hello" },
    ] });
    await failUncertain(h, 500);
    const recoveryId = h.uncertainSendRecoveryBySession[7].id;
    h.inputEl.value = "hello";
    h.inputEditGeneration += 1;

    h.fetchMode = "throw";
    await h.recheckUncertainSend(7, recoveryId);
    assert.equal(h.inputEl.value, "hello");
    assert.equal(h.recheckSendBtn.hidden, false);

    h.fetchMode = "list";
    h.messages = [
      { id: 6, role: "user", content: "hello" },
      { id: 8, role: "user", content: "hello" },
    ];
    await h.recheckUncertainSend(7, recoveryId);
    assert.equal(h.inputEl.value, "hello");
    assert.equal(h.lastStatus.text, "消息已保存，回复状态尚未确定");
    assert.equal(h.postCount, 0);
  });

  it("a recheck finishing in another session cannot overwrite its draft or view", async function () {
    reset(h, { inputValue: "hello", messages: [
      { id: 6, role: "user", content: "hello" },
    ] });
    await failUncertain(h, 500);
    const recoveryId = h.uncertainSendRecoveryBySession[7].id;
    h.fetchMode = "defer";
    const pending = h.recheckUncertainSend(7, recoveryId);
    h.currentSessionId = 8;
    h.inputEl.value = "session eight draft";
    h.rendered = null;
    h.lastStatus = null;
    h.deferredResolve([
      { id: 6, role: "user", content: "hello" },
      { id: 7, role: "assistant", content: "late answer" },
    ]);
    await pending;
    assert.equal(h.inputEl.value, "session eight draft");
    assert.equal(h.rendered, null);
    assert.equal(h.lastStatus, null);
  });

  it("switching away and back lets newer history invalidate an old recheck", async function () {
    reset(h, { inputValue: "hello", messages: [
      { id: 6, role: "user", content: "hello" },
    ] });
    await failUncertain(h, 500);
    const recoveryId = h.uncertainSendRecoveryBySession[7].id;
    h.fetchMode = "defer";
    const oldRecheck = h.recheckUncertainSend(7, recoveryId);
    h.currentSessionId = 8;
    h.inputEl.value = "new draft";
    h.currentSessionId = 7;

    const newest = [
      { id: 6, role: "user", content: "hello" },
      { id: 9, role: "assistant", content: "newest history" },
    ];
    h.fetchMode = "list";
    h.messages = newest;
    await h.loadMessages(7);
    assert.equal(h.rendered, newest);
    assert.equal(h.uncertainSendRecoveryBySession[7], undefined);

    h.deferredResolve([
      { id: 6, role: "user", content: "hello" },
      { id: 7, role: "assistant", content: "stale answer" },
    ]);
    await oldRecheck;
    assert.equal(h.rendered, newest);
    assert.equal(h.inputEl.value, "new draft");
    assert.equal(h.lastStatus, null);
  });

  it("history started before recovery still invalidates it when applied later", async function () {
    reset(h, { inputValue: "hello", fetchMode: "defer" });
    const historyLoad = h.loadMessages(7);
    const initialRecovery = failUncertain(h, 500);
    h.deferredResolves[1]([{ id: 6, role: "user", content: "hello" }]);
    await initialRecovery;
    const recoveryId = h.uncertainSendRecoveryBySession[7].id;
    const oldRecheck = h.recheckUncertainSend(7, recoveryId);

    const newest = [
      { id: 6, role: "user", content: "hello" },
      { id: 9, role: "assistant", content: "newest history" },
    ];
    h.inputEl.value = "new draft";
    h.inputEditGeneration += 1;
    h.deferredResolves[0](newest);
    await historyLoad;
    assert.equal(h.rendered, newest);
    assert.equal(h.uncertainSendRecoveryBySession[7], undefined);

    h.deferredResolves[2]([
      { id: 6, role: "user", content: "hello" },
      { id: 7, role: "assistant", content: "stale answer" },
    ]);
    await oldRecheck;
    assert.equal(h.rendered, newest);
    assert.equal(h.inputEl.value, "new draft");
    assert.equal(h.lastStatus, null);
  });

  it("switching back with still no reply restores the pending recheck UI", async function () {
    reset(h, { inputValue: "hello", messages: [
      { id: 6, role: "user", content: "hello" },
    ] });
    await failUncertain(h, 500);
    const recoveryId = h.uncertainSendRecoveryBySession[7].id;
    h.fetchMode = "defer";
    const oldRecheck = h.recheckUncertainSend(7, recoveryId);
    h.currentSessionId = 8;
    h.inputEl.value = "session eight draft";
    h.currentSessionId = 7;
    h.inputEl.value = "session seven draft";

    h.fetchMode = "list";
    h.messages = [{ id: 6, role: "user", content: "hello" }];
    await h.loadMessages(7);
    h.deferredResolve([
      { id: 6, role: "user", content: "hello" },
      { id: 7, role: "assistant", content: "stale answer" },
    ]);
    await oldRecheck;

    assert.equal(h.inputEl.value, "session seven draft");
    assert.equal(h.lastStatus.text, "消息已保存，回复状态尚未确定");
    assert.equal(h.recheckSendBtn.hidden, false);
    assert.equal(h.recheckSendBtn.disabled, false);
    assert.equal(h.uncertainSendRecoveryBySession[7].id, recoveryId);
    assert.equal(h.postCount, 0);
  });

  it("background recheck success does not refresh sessions or disturb the visible session", async function () {
    reset(h, { inputValue: "hello", messages: [
      { id: 6, role: "user", content: "hello" },
    ] });
    await failUncertain(h, 500);
    const recoveryId = h.uncertainSendRecoveryBySession[7].id;
    h.fetchMode = "defer";
    const recheck = h.recheckUncertainSend(7, recoveryId);
    h.currentSessionId = 8;
    h.inputEl.value = "session eight draft";
    h.lastStatus = { text: "session eight status", isError: false };
    h.rendered = [{ id: 30, role: "assistant", content: "session eight" }];
    const visibleMessages = h.rendered;
    h.refreshSessions = async function () {
      throw new Error("recheck must not refresh the global session list");
    };

    h.deferredResolve([
      { id: 6, role: "user", content: "hello" },
      { id: 7, role: "assistant", content: "session seven answer" },
    ]);
    await recheck;
    assert.equal(h.inputEl.value, "session eight draft");
    assert.equal(h.lastStatus.text, "session eight status");
    assert.equal(h.rendered, visibleMessages);
    assert.equal(h.postCount, 0);
  });

  it("history GET failure preserves a confirmed pending recheck and draft", async function () {
    reset(h, { inputValue: "hello", messages: [
      { id: 6, role: "user", content: "hello" },
    ] });
    await failUncertain(h, 500);
    const recoveryId = h.uncertainSendRecoveryBySession[7].id;
    h.inputEl.value = "session seven draft";
    h.inputEditGeneration += 1;
    h.fetchMode = "throw";

    await h.loadMessages(7);

    assert.equal(h.uncertainSendRecoveryBySession[7].id, recoveryId);
    assert.equal(h.uncertainSendRecoveryBySession[7].phase, "pending");
    assert.equal(h.recheckSendBtn.hidden, false);
    assert.equal(h.recheckSendBtn.disabled, false);
    assert.equal(h.inputEl.value, "session seven draft");
    assert.equal(h.lastStatus.text, "network down");
    assert.equal(h.postCount, 0);
  });

  it("invalid history preserves a confirmed pending recheck and draft", async function () {
    reset(h, { inputValue: "hello", messages: [
      { id: 6, role: "user", content: "hello" },
    ] });
    await failUncertain(h, 500);
    const recoveryId = h.uncertainSendRecoveryBySession[7].id;
    h.inputEl.value = "session seven draft";
    h.inputEditGeneration += 1;
    h.fetchMessages = async function () { return null; };

    await h.loadMessages(7);

    assert.equal(h.uncertainSendRecoveryBySession[7].id, recoveryId);
    assert.equal(h.uncertainSendRecoveryBySession[7].phase, "pending");
    assert.equal(h.recheckSendBtn.hidden, false);
    assert.equal(h.recheckSendBtn.disabled, false);
    assert.equal(h.inputEl.value, "session seven draft");
    assert.equal(h.lastStatus.text, "The server returned an invalid response.");
    assert.equal(h.postCount, 0);
  });

  it("an older history snapshot cannot undo a newer recheck success", async function () {
    reset(h, { inputValue: "hello", messages: [
      { id: 6, role: "user", content: "hello" },
    ] });
    await failUncertain(h, 500);
    const recoveryId = h.uncertainSendRecoveryBySession[7].id;
    const renderRecoveredMessages = h.renderMessages;
    h.renderMessages = function (messages) {
      renderRecoveredMessages(messages);
      h.sessionLastMessageId[7] = messages[messages.length - 1].id;
      h.sessionLastMessageBoundaryKnown[7] = true;
    };
    h.fetchMode = "defer";

    const oldHistoryLoad = h.loadMessages(7);
    const recheck = h.recheckUncertainSend(7, recoveryId);
    const recovered = [
      { id: 6, role: "user", content: "hello" },
      { id: 7, role: "assistant", content: "late answer" },
    ];
    h.deferredResolves[1](recovered);
    await recheck;
    assert.equal(h.rendered, recovered);
    assert.equal(h.sessionLastMessageId[7], 7);

    h.deferredResolves[0]([{ id: 6, role: "user", content: "hello" }]);
    await oldHistoryLoad;

    assert.equal(h.rendered, recovered);
    assert.equal(h.sessionLastMessageId[7], 7);
    assert.equal(h.sessionLastMessageBoundaryKnown[7], true);
    assert.equal(h.lastStatus, null);
    assert.equal(h.recheckSendBtn.hidden, true);
    assert.equal(h.postCount, 0);
  });

  it("an older rejected history request cannot undo a newer recheck", async function () {
    reset(h, { inputValue: "hello", messages: [
      { id: 6, role: "user", content: "hello" },
    ] });
    await failUncertain(h, 500);
    const recoveryId = h.uncertainSendRecoveryBySession[7].id;
    h.inputEl.value = "session seven draft";
    h.inputEditGeneration += 1;
    h.fetchMode = "defer";

    const oldHistoryLoad = h.loadMessages(7);
    const recheck = h.recheckUncertainSend(7, recoveryId);
    const recovered = [
      { id: 6, role: "user", content: "hello" },
      { id: 7, role: "assistant", content: "late answer" },
    ];
    h.deferredResolves[1](recovered);
    await recheck;
    h.deferredRejects[0](new Error("stale history failure"));
    await oldHistoryLoad;

    assert.equal(h.rendered, recovered);
    assert.equal(h.sessionLastMessageId[7], 7);
    assert.equal(h.sessionLastMessageBoundaryKnown[7], true);
    assert.equal(h.lastStatus, null);
    assert.equal(h.inputEl.value, "session seven draft");
    assert.equal(h.recheckSendBtn.hidden, true);
    assert.equal(h.postCount, 0);
  });

  it("an older invalid history response cannot undo a newer recheck", async function () {
    reset(h, { inputValue: "hello", messages: [
      { id: 6, role: "user", content: "hello" },
    ] });
    await failUncertain(h, 500);
    const recoveryId = h.uncertainSendRecoveryBySession[7].id;
    h.inputEl.value = "session seven draft";
    h.inputEditGeneration += 1;
    h.fetchMode = "defer";

    const oldHistoryLoad = h.loadMessages(7);
    const recheck = h.recheckUncertainSend(7, recoveryId);
    const recovered = [
      { id: 6, role: "user", content: "hello" },
      { id: 7, role: "assistant", content: "late answer" },
    ];
    h.deferredResolves[1](recovered);
    await recheck;
    h.deferredResolves[0](null);
    await oldHistoryLoad;

    assert.equal(h.rendered, recovered);
    assert.equal(h.sessionLastMessageId[7], 7);
    assert.equal(h.sessionLastMessageBoundaryKnown[7], true);
    assert.equal(h.lastStatus, null);
    assert.equal(h.inputEl.value, "session seven draft");
    assert.equal(h.recheckSendBtn.hidden, true);
    assert.equal(h.postCount, 0);
  });

  it("a newer stale history snapshot restores pending instead of Loading", async function () {
    reset(h, { inputValue: "hello", messages: [
      { id: 6, role: "user", content: "hello" },
    ] });
    await failUncertain(h, 500);
    const recoveryId = h.uncertainSendRecoveryBySession[7].id;
    h.sessionLastMessageId[7] = 9;
    h.sessionLastMessageBoundaryKnown[7] = true;
    h.inputEl.value = "session seven draft";
    h.inputEditGeneration += 1;
    h.fetchMode = "defer";

    const oldRecheck = h.recheckUncertainSend(7, recoveryId);
    const newerHistoryLoad = h.loadMessages(7);
    h.deferredResolves[1]([{ id: 6, role: "user", content: "hello" }]);
    await newerHistoryLoad;

    assert.equal(h.lastStatus.text, "消息已保存，回复状态尚未确定");
    assert.equal(h.recheckSendBtn.hidden, false);
    assert.equal(h.recheckSendBtn.disabled, false);
    assert.equal(h.uncertainSendRecoveryBySession[7].phase, "pending");
    assert.equal(h.sessionLastMessageId[7], 9);
    assert.equal(h.sessionLastMessageBoundaryKnown[7], true);
    assert.equal(h.inputEl.value, "session seven draft");

    h.deferredResolves[0]([
      { id: 6, role: "user", content: "hello" },
      { id: 7, role: "assistant", content: "invalidated answer" },
    ]);
    await oldRecheck;
    assert.equal(h.lastStatus.text, "消息已保存，回复状态尚未确定");
    assert.equal(h.sessionLastMessageId[7], 9);
    assert.equal(h.inputEl.value, "session seven draft");
    assert.equal(h.postCount, 0);
  });

  it("initial recovery success in another session never refreshes the session list", async function () {
    reset(h, { inputValue: "hello", fetchMode: "defer" });
    const initialRecovery = failUncertain(h, 500);
    h.currentSessionId = 8;
    h.inputEl.value = "session eight draft";
    h.lastStatus = { text: "session eight status", isError: false };
    h.rendered = [{ id: 30, role: "assistant", content: "session eight" }];
    const visibleMessages = h.rendered;
    h.refreshSessions = async function () {
      throw new Error("initial recovery must not refresh the global session list");
    };

    h.deferredResolve([
      { id: 6, role: "user", content: "hello" },
      { id: 7, role: "assistant", content: "session seven answer" },
    ]);
    await initialRecovery;

    assert.equal(h.inputEl.value, "session eight draft");
    assert.equal(h.lastStatus.text, "session eight status");
    assert.equal(h.rendered, visibleMessages);
    assert.equal(h.uncertainSendRecoveryBySession[7], undefined);
    assert.equal(h.sessionLastMessageId[7], 7);
    assert.equal(h.fetchCount, 1);
    assert.equal(h.postCount, 0);
  });

  it("first-message recovery refreshes the New Chat title", async function () {
    reset(h, { boundary: 0, inputValue: "first message" });
    h.sessions = [{ id: 7, title: "New Chat" }];
    h.refreshRecoveredSessionTitle = function (sessionId) {
      assert.equal(sessionId, 7);
      h.sessions[0].title = "first message";
    };
    const recovered = [
      { id: 6, role: "user", content: "first message" },
      { id: 7, role: "assistant", content: "late answer" },
    ];

    await h.applyUncertainSendOutcome(
      { sessionId: 7, inputContext: null },
      { status: "succeeded", messages: recovered, observedLastMessageId: 7 },
      false,
    );

    assert.equal(h.rendered, recovered);
    assert.equal(h.sessions[0].title, "first message");
  });

  it("session deletion invalidates an outstanding recheck", async function () {
    reset(h, { inputValue: "hello", messages: [
      { id: 6, role: "user", content: "hello" },
    ] });
    await failUncertain(h, 500);
    const recoveryId = h.uncertainSendRecoveryBySession[7].id;
    h.fetchMode = "defer";
    const oldRecheck = h.recheckUncertainSend(7, recoveryId);
    h.currentSessionId = 8;
    h.inputEl.value = "other session draft";
    h.lastStatus = null;
    h.removeSessionLocally(7);
    h.deferredResolve([
      { id: 6, role: "user", content: "hello" },
      { id: 7, role: "assistant", content: "deleted session answer" },
    ]);
    await oldRecheck;
    assert.equal(h.uncertainSendRecoveryBySession[7], undefined);
    assert.equal(h.inputEl.value, "other session draft");
    assert.equal(h.lastStatus, null);
    assert.equal(h.sessions.some(function (item) { return item.id === 7; }), false);
  });

});

function installTitleRefreshHarness(h, sessionIds) {
  h.sessions = sessionIds.map(function (id) {
    return {
      id: id,
      title: "New Chat " + id,
      interaction_mode: "receive_teaching",
      llm_profile_status: "ready",
      updated_at: "old-" + id,
    };
  });
  h.currentSessionId = sessionIds[0];
  h.sessionTitleEl = { textContent: h.sessions[0].title };
  h.titleLabels = {};
  h.titleButtons = h.sessions.map(function (session) {
    const label = { textContent: session.title };
    h.titleLabels[session.id] = label;
    return {
      dataset: { sessionId: String(session.id) },
      querySelector: function (selector) {
        return selector === ".session-item-label" ? label : null;
      },
    };
  });
  h.sessionListEl = {
    querySelectorAll: function () { return h.titleButtons; },
  };
  h.findSessionButton = function (buttons, sessionId) {
    for (const button of buttons) {
      if (button.dataset.sessionId === String(sessionId)) return button;
    }
    return null;
  };
  h.titleRequests = [];
  h.fetchAndValidateOneSession = function (sessionId) {
    const request = { sessionId: sessionId };
    request.promise = new Promise(function (resolve) { request.resolve = resolve; });
    h.titleRequests.push(request);
    return request.promise;
  };
  h.fullListRenders = 0;
  h.fullUiSyncs = 0;
  h.renderSessionListOrError = function () { h.fullListRenders += 1; };
  h.syncCurrentSessionUI = function () { h.fullUiSyncs += 1; };
  return h;
}

function buildTitleRefreshHarness(sessionIds) {
  return installTitleRefreshHarness(buildHarness(), sessionIds || [7, 8]);
}

function recoveredTitleResult(sessionId, title) {
  return {
    status: "ok",
    session: {
      id: sessionId,
      title: title,
      interaction_mode: "corrective",
      llm_profile_status: "ready",
      updated_at: "new-" + sessionId,
    },
  };
}

async function settleTitleRequest(request, result) {
  request.resolve(result);
  await Promise.resolve();
  await Promise.resolve();
}

describe("recovered session title refresh", function () {
  it("does not block message recovery and updates only the selected target title", async function () {
    const h = buildTitleRefreshHarness();
    const originalTarget = h.sessions[0];
    const originalOther = h.sessions[1];
    h.sessionLastMessageId[7] = 0;
    h.sessionLastMessageBoundaryKnown[7] = true;
    h.inputEl.value = "next draft";
    h.postCount = 1;
    const recovered = [
      { id: 6, role: "user", content: "first message" },
      { id: 7, role: "assistant", content: "late answer" },
    ];

    await h.applyUncertainSendOutcome(
      { sessionId: 7, inputContext: null },
      { status: "succeeded", messages: recovered, observedLastMessageId: 7 },
      false,
    );

    assert.equal(h.rendered, recovered);
    assert.equal(h.titleRequests.length, 1);
    assert.equal(h.sessions[0].title, "New Chat 7");
    assert.equal(h.titleLabels[7].textContent, "New Chat 7");
    assert.equal(h.sessionTitleEl.textContent, "New Chat 7");
    assert.equal(h.postCount, 1);
    assert.equal(h.refreshCount, 0);

    await settleTitleRequest(
      h.titleRequests[0],
      recoveredTitleResult(7, "first message"),
    );

    assert.notEqual(h.sessions[0], originalTarget);
    assert.equal(h.sessions[0].title, "first message");
    assert.equal(h.sessions[0].interaction_mode, "receive_teaching");
    assert.equal(h.sessions[0].updated_at, "old-7");
    assert.equal(h.sessions[1], originalOther);
    assert.equal(h.titleLabels[7].textContent, "first message");
    assert.equal(h.sessionTitleEl.textContent, "first message");
    assert.equal(h.inputEl.value, "next draft");
    assert.equal(h.sessionLastMessageId[7], 7);
    assert.equal(h.postCount, 1);
    assert.equal(h.refreshCount, 0);
    assert.equal(h.fullListRenders, 0);
    assert.equal(h.fullUiSyncs, 0);
  });

  it("allows concurrent A and B title reads in either return order", async function () {
    for (const order of [[7, 8], [8, 7]]) {
      const h = buildTitleRefreshHarness();
      h.currentSessionId = 8;
      h.sessionTitleEl.textContent = "New Chat 8";
      const promises = {
        7: h.refreshRecoveredSessionTitle(7),
        8: h.refreshRecoveredSessionTitle(8),
      };
      const requests = {};
      for (const request of h.titleRequests) requests[request.sessionId] = request;

      requests[order[0]].resolve(recoveredTitleResult(order[0], "Title " + order[0]));
      await promises[order[0]];
      assert.equal(h.sessions.find(function (s) { return s.id === order[0]; }).title,
        "Title " + order[0]);

      requests[order[1]].resolve(recoveredTitleResult(order[1], "Title " + order[1]));
      await promises[order[1]];
      assert.equal(h.sessions.find(function (s) { return s.id === 7; }).title, "Title 7");
      assert.equal(h.sessions.find(function (s) { return s.id === 8; }).title, "Title 8");
      assert.equal(h.titleLabels[7].textContent, "Title 7");
      assert.equal(h.titleLabels[8].textContent, "Title 8");
      assert.equal(h.sessionTitleEl.textContent, "Title 8");
      assert.equal(h.postCount, 0);
      assert.equal(h.refreshCount, 0);
      assert.equal(h.fullListRenders, 0);
      assert.equal(h.fullUiSyncs, 0);
    }
  });

  it("drops a late title after a manual rename or mode update", async function () {
    for (const replaceTarget of [true, false]) {
      const h = buildTitleRefreshHarness();
      const original = h.sessions[0];
      const pending = h.refreshRecoveredSessionTitle(7);
      const updated = Object.assign({}, original, {
        title: "Manual title",
        interaction_mode: "corrective",
      });
      if (replaceTarget) {
        h.sessions[0] = updated;
      } else {
        original.title = updated.title;
        original.interaction_mode = updated.interaction_mode;
      }
      h.titleLabels[7].textContent = "Manual title";
      h.sessionTitleEl.textContent = "Manual title";
      h.currentInteractionModeDraft = "corrective";

      h.titleRequests[0].resolve(recoveredTitleResult(7, "stale automatic title"));
      assert.equal(await pending, false);
      assert.equal(h.sessions[0].title, "Manual title");
      assert.equal(h.sessions[0].interaction_mode, "corrective");
      assert.equal(h.titleLabels[7].textContent, "Manual title");
      assert.equal(h.sessionTitleEl.textContent, "Manual title");
      assert.equal(h.currentInteractionModeDraft, "corrective");
      assert.equal(h.postCount, 0);
      assert.equal(h.refreshCount, 0);
    }
  });

  it("allows a second user send and drops the old title after its list refresh", async function () {
    const h = installTitleRefreshHarness(buildSendHarness(), [7, 8]);
    h.sessionLastMessageId[7] = 0;
    h.sessionLastMessageBoundaryKnown[7] = true;
    h.postCount = 1;
    await h.applyUncertainSendOutcome(
      { sessionId: 7, inputContext: null },
      {
        status: "succeeded",
        messages: [
          { id: 6, role: "user", content: "first" },
          { id: 7, role: "assistant", content: "first answer" },
        ],
        observedLastMessageId: 7,
      },
      false,
    );
    assert.equal(h.titleRequests.length, 1);
    assert.equal(h.postCount, 1);
    assert.equal(h.refreshCount, 0);

    h.inputEl.value = "second";
    h.sendSessionMessageRequest = async function () {
      h.postCount += 1;
      return {
        user_message: { id: 20, role: "user", content: "second" },
        assistant_message: { id: 21, role: "assistant", content: "second answer" },
      };
    };
    h.refreshSessions = async function () {
      h.refreshCount += 1;
      const latest = Object.assign({}, h.sessions[0], {
        title: "second send title",
        interaction_mode: "corrective",
      });
      h.sessions = [latest, h.sessions[1]];
      h.titleLabels[7].textContent = latest.title;
      h.sessionTitleEl.textContent = latest.title;
    };

    await h.sendMessage("second");
    assert.equal(h.postCount, 2);
    assert.equal(h.refreshCount, 1);
    assert.equal(h.appended.length, 2);
    assert.equal(h.sessionLastMessageId[7], 21);

    await settleTitleRequest(
      h.titleRequests[0],
      recoveredTitleResult(7, "stale first-message title"),
    );
    assert.equal(h.sessions[0].title, "second send title");
    assert.equal(h.sessions[0].interaction_mode, "corrective");
    assert.equal(h.titleLabels[7].textContent, "second send title");
    assert.equal(h.sessionTitleEl.textContent, "second send title");
    assert.equal(h.postCount, 2);
    assert.equal(h.refreshCount, 1);
  });

  it("ignores failed, invalid, and 404 title responses without removal", async function () {
    for (const result of [
      { status: "failed" },
      { status: "invalid_response" },
      { status: "not_found" },
    ]) {
      const h = buildTitleRefreshHarness();
      const originalArray = h.sessions;
      const originalTarget = h.sessions[0];
      h.inputEl.value = "unchanged draft";
      h.removeSessionLocally = function () { throw new Error("must not remove"); };
      const pending = h.refreshRecoveredSessionTitle(7);
      h.titleRequests[0].resolve(result);
      assert.equal(await pending, false);
      assert.equal(h.sessions, originalArray);
      assert.equal(h.sessions[0], originalTarget);
      assert.equal(h.sessions[0].title, "New Chat 7");
      assert.equal(h.currentSessionId, 7);
      assert.equal(h.sessionTitleEl.textContent, "New Chat 7");
      assert.equal(h.titleLabels[7].textContent, "New Chat 7");
      assert.equal(h.inputEl.value, "unchanged draft");
      assert.equal(h.lastStatus, null);
      assert.equal(h.postCount, 0);
      assert.equal(h.refreshCount, 0);
    }
  });

  it("does not reinsert a target deleted while its title read is pending", async function () {
    const h = buildTitleRefreshHarness();
    const other = h.sessions[1];
    const otherMessages = [{ id: 30, role: "assistant", content: "session eight" }];
    h.currentSessionId = 8;
    h.sessionTitleEl.textContent = "New Chat 8";
    h.rendered = otherMessages;
    h.inputEl.value = "session eight draft";
    const pending = h.refreshRecoveredSessionTitle(7);
    h.removeSessionLocally(7);
    h.titleRequests[0].resolve(recoveredTitleResult(7, "deleted title"));
    assert.equal(await pending, false);
    assert.equal(h.sessions.some(function (s) { return s.id === 7; }), false);
    assert.equal(h.sessions[0], other);
    assert.equal(h.currentSessionId, 8);
    assert.equal(h.rendered, otherMessages);
    assert.equal(h.inputEl.value, "session eight draft");
    assert.equal(h.sessionTitleEl.textContent, "New Chat 8");
    assert.equal(h.postCount, 0);
    assert.equal(h.refreshCount, 0);
  });

  it("keeps 409 and 503 send protection after a title refresh", async function () {
    for (const block of ["conflict", "profile_unavailable"]) {
      const h = buildTitleRefreshHarness();
      h.sessionSendBlocks[7] = block;
      const uncertain = { requestedProfileId: "other" };
      h.sessionSwitchUncertain[7] = uncertain;
      const pending = h.refreshRecoveredSessionTitle(7);
      h.titleRequests[0].resolve(recoveredTitleResult(7, "recovered title"));
      assert.equal(await pending, true);
      assert.equal(h.sessions[0].title, "recovered title");
      assert.equal(h.sessionSendBlocks[7], block);
      assert.equal(h.sessionSwitchUncertain[7], uncertain);
      assert.equal(h.fullUiSyncs, 0);
      assert.equal(h.postCount, 0);
      assert.equal(h.refreshCount, 0);
    }
  });

  it("background title updates preserve B messages, drafts, and rename input", async function () {
    const h = buildTitleRefreshHarness();
    const other = h.sessions[1];
    const otherMessages = [{ id: 30, role: "assistant", content: "session eight" }];
    const renameInput = { value: "B unsaved rename", focused: true };
    h.currentSessionId = 8;
    h.sessionTitleEl.textContent = "New Chat 8";
    h.rendered = otherMessages;
    h.inputEl.value = "B message draft";
    h.inputEditGeneration = 4;
    h.lastStatus = { text: "B status", isError: false };
    h.isRenaming = true;
    h.renamingSessionId = 8;

    const pending = h.refreshRecoveredSessionTitle(7);
    h.titleRequests[0].resolve(recoveredTitleResult(7, "A recovered title"));
    assert.equal(await pending, true);

    assert.equal(h.sessions.find(function (s) { return s.id === 7; }).title,
      "A recovered title");
    assert.equal(h.sessions[1], other);
    assert.equal(h.titleLabels[7].textContent, "A recovered title");
    assert.equal(h.titleLabels[8].textContent, "New Chat 8");
    assert.equal(h.sessionTitleEl.textContent, "New Chat 8");
    assert.equal(h.rendered, otherMessages);
    assert.equal(h.inputEl.value, "B message draft");
    assert.equal(h.inputEditGeneration, 4);
    assert.equal(h.lastStatus.text, "B status");
    assert.equal(renameInput.value, "B unsaved rename");
    assert.equal(renameInput.focused, true);
    assert.equal(h.isRenaming, true);
    assert.equal(h.renamingSessionId, 8);
    assert.equal(h.fullListRenders, 0);
    assert.equal(h.fullUiSyncs, 0);
    assert.equal(h.postCount, 0);
    assert.equal(h.refreshCount, 0);
  });
});

function buildSendHarness() {
  const h = buildHarness();
  h.isSending = false;
  h.isInitializing = false;
  h.isCreatingSession = false;
  h.isProfileSwitching = false;
  h.isDeletingSession = false;
  h.isInteractionModeSwitching = false;
  h.isTeachingStrategySwitching = false;
  h.reviewTargetBusy = function () { return false; };
  h.ensureSession = async function () { return true; };
  h.currentSessionWritable = function () { return true; };
  h.setSendingState = function (value) { h.isSending = value; };
  h.isValidSendMessageResponse = function () { return true; };
  h.sendSessionMessageRequest = function () {
    h.postCount += 1;
    return new Promise(function (resolve) { h.deferredResolve = resolve; });
  };
  h.appendMessage = function (role, content) {
    h.appended.push({ role: role, content: content });
  };
  h.appended = [];
  h.scrollMessagesToBottom = function () {};
  vm.runInContext(extractFunction("sendMessage"), h);
  return h;
}

describe("real sendMessage success/session guard", function () {
  it("does not clear a draft typed after switching sessions", async function () {
    const h = buildSendHarness();
    h.currentSessionId = 7;
    h.sessionLastMessageId[7] = 5;
    h.sessionLastMessageBoundaryKnown[7] = true;
    h.inputEl.value = "old draft";
    h.inputEl.style.height = "20px";

    const pending = h.sendMessage("old draft");
    h.currentSessionId = 8;
    h.inputEl.value = "new session draft";
    h.inputEl.style.height = "34px";
    h.deferredResolve({
      user_message: { id: 10, role: "user", content: "old draft" },
      assistant_message: { id: 11, role: "assistant", content: "answer" },
    });
    await pending;

    assert.equal(h.inputEl.value, "new session draft");
    assert.equal(h.inputEl.style.height, "34px");
    assert.equal(h.appended.length, 0);
    assert.equal(h.sessionLastMessageId[7], 11);
    assert.equal(h.sessionLastMessageBoundaryKnown[7], true);
    assert.equal(h.refreshCount, 1);
  });

  it("still clears and renders when the sending session remains selected", async function () {
    const h = buildSendHarness();
    h.currentSessionId = 7;
    h.sessionLastMessageId[7] = 5;
    h.sessionLastMessageBoundaryKnown[7] = true;
    h.inputEl.value = "draft";
    h.inputEl.style.height = "20px";

    const pending = h.sendMessage("draft");
    h.deferredResolve({
      user_message: { id: 10, role: "user", content: "draft" },
      assistant_message: { id: 11, role: "assistant", content: "answer" },
    });
    await pending;

    assert.equal(h.inputEl.value, "");
    assert.equal(h.inputEl.style.height, "");
    assert.equal(h.appended.length, 2);
    assert.equal(h.lastStatus, null);
  });

  it("invalid 2xx enters pending recovery and recheck adds no POST", async function () {
    const h = buildSendHarness();
    h.currentSessionId = 7;
    h.sessionLastMessageId[7] = 5;
    h.sessionLastMessageBoundaryKnown[7] = true;
    h.inputEl.value = "hello";
    h.isValidSendMessageResponse = function () { return false; };
    h.sendSessionMessageRequest = async function () {
      h.postCount += 1;
      return { invalid: true };
    };
    h.messages = [{ id: 6, role: "user", content: "hello" }];

    await h.sendMessage("hello");
    assert.equal(h.lastStatus.text, "消息已保存，回复状态尚未确定");
    assert.equal(h.recheckSendBtn.hidden, false);
    assert.equal(h.postCount, 1);
    const recoveryId = h.uncertainSendRecoveryBySession[7].id;

    h.inputEl.value = "hello";
    h.inputEditGeneration += 1;
    h.messages = [
      { id: 6, role: "user", content: "hello" },
      { id: 7, role: "assistant", content: "late answer" },
    ];
    await h.recheckUncertainSend(7, recoveryId);
    assert.equal(h.postCount, 1);
    assert.equal(h.inputEl.value, "hello");
    assert.equal(h.rendered.length, 2);
  });

  it("a newer send result invalidates an older recheck", async function () {
    const h = buildSendHarness();
    h.currentSessionId = 7;
    h.sessionLastMessageId[7] = 5;
    h.sessionLastMessageBoundaryKnown[7] = true;
    h.inputEl.value = "hello";
    h.isValidSendMessageResponse = function () { return false; };
    h.sendSessionMessageRequest = async function () {
      h.postCount += 1;
      return { invalid: true };
    };
    h.messages = [{ id: 6, role: "user", content: "hello" }];
    await h.sendMessage("hello");
    const recoveryId = h.uncertainSendRecoveryBySession[7].id;

    h.fetchMode = "defer";
    const oldRecheck = h.recheckUncertainSend(7, recoveryId);
    h.isValidSendMessageResponse = function () { return true; };
    h.sendSessionMessageRequest = async function () {
      h.postCount += 1;
      return {
        user_message: { id: 20, role: "user", content: "newer" },
        assistant_message: { id: 21, role: "assistant", content: "new answer" },
      };
    };
    h.inputEl.value = "newer";
    await h.sendMessage("newer");
    h.inputEl.value = "subsequent draft";
    h.inputEditGeneration += 1;
    h.lastStatus = { text: "newest status", isError: false };

    h.deferredResolve([
      { id: 6, role: "user", content: "hello" },
      { id: 7, role: "assistant", content: "stale answer" },
    ]);
    await oldRecheck;
    assert.equal(h.sessionLastMessageId[7], 21);
    assert.equal(h.inputEl.value, "subsequent draft");
    assert.equal(h.lastStatus.text, "newest status");
    assert.equal(h.rendered.length, 1);
    assert.equal(h.rendered[0].content, "hello");
    assert.equal(h.appended.length, 2);
    assert.equal(h.postCount, 2);
  });

  async function finishSendBeforeOldHistory(outcome) {
    const h = buildSendHarness();
    h.currentSessionId = 7;
    h.currentProfileDraftId = null;
    h.sessionLastMessageId[7] = 5;
    h.sessionLastMessageBoundaryKnown[7] = true;
    h.inputEl.value = "hello";
    h.fetchMode = "defer";
    h.registry = function () { return {}; };
    h.planProfileDraftForSelection = function () { return {}; };
    h.applySelectionDraftPlan = function () {};
    h.findSessionInList = function (id) {
      return h.sessions.find(function (item) { return item.id === id; });
    };
    h.setInteractionModeDraftForSession = function () {};
    h.renderInteractionModeBar = function () {};
    h.loadHistoryReviewSession = function () {};

    const oldHistoryLoad = h.loadMessages(7);
    h.rendered = [];
    h.appendMessage = function (role, content) {
      h.appended.push({ role: role, content: content });
      h.rendered.push({
        id: role === "user" ? 10 : 11,
        role: role,
        content: content,
      });
    };
    h.sendSessionMessageRequest = async function (sessionId, text) {
      h.postCount += 1;
      assert.equal(sessionId, 7);
      assert.equal(text, "hello");
      return {
        user_message: { id: 10, role: "user", content: "hello" },
        assistant_message: { id: 11, role: "assistant", content: "answer" },
      };
    };

    await h.sendMessage("hello");
    assert.equal(h.rendered.length, 2);
    assert.equal(h.rendered[1].content, "answer");
    assert.equal(h.lastStatus, null);
    h.inputEl.value = "next draft";
    h.inputEditGeneration += 1;

    if (outcome === "reject") {
      h.deferredRejects[0](new Error("stale history failure"));
    } else if (outcome === "invalid") {
      h.deferredResolves[0](null);
    } else {
      h.deferredRejects[0](new h.ApiError(404, "stale not found"));
    }
    await oldHistoryLoad;

    assert.equal(h.currentSessionId, 7);
    assert.equal(h.sessions.length, 2);
    assert.equal(h.sessions.some(function (item) { return item.id === 7; }), true);
    assert.equal(h.rendered.length, 2);
    assert.equal(h.rendered[1].content, "answer");
    assert.equal(h.sessionLastMessageId[7], 11);
    assert.equal(h.sessionLastMessageBoundaryKnown[7], true);
    assert.equal(h.inputEl.value, "next draft");
    assert.equal(h.lastStatus, null);
    assert.equal(h.postCount, 1);
  }

  it("a rejected history GET started before a successful send cannot clear the reply", async function () {
    await finishSendBeforeOldHistory("reject");
  });

  it("an invalid history GET started before a successful send cannot clear the reply", async function () {
    await finishSendBeforeOldHistory("invalid");
  });

  it("a stale 404 history GET started before a successful send cannot remove the session", async function () {
    await finishSendBeforeOldHistory("404");
  });

  it("New Chat hides the previous session's pending recheck button", async function () {
    const h = buildSendHarness();
    h.currentSessionId = 7;
    h.sessions = [{ id: 7 }];
    h.uncertainSendRecoveryBySession[7] = {
      id: 1,
      sessionId: 7,
      phase: "pending",
    };
    h.syncUncertainSendRecoveryControl();
    assert.equal(h.recheckSendBtn.hidden, false);

    h.selectedProfileId = "profile-1";
    h.createSessionRequest = async function () {
      return {
        id: 9,
        title: "New chat",
        created_at: "2026-11-27T00:00:00Z",
        updated_at: "2026-11-27T00:00:00Z",
        llm_profile_id: "profile-1",
        llm_profile_label: "Fake",
        llm_profile_status: "ready",
        llm_model_snapshot: "fake",
      };
    };
    h.isValidSessionResponse = function () { return true; };
    h.renderCurrentSessionMeta = function () {};
    h.updateControlStates = function () {};
    h.renderCurrentProfileBar = function () {};
    h.renderInteractionModeBar = function () {};
    h.renderHistoryReviewPanel = function () {};
    h.setInteractionModeDraftForSession = function () {};
    h.closeSidebarOnMobile = function () {};
    h.inputEl.focus = function () {};
    h.newChatBtn = { disabled: false, focus: function () {} };
    h.sessionCompatibilityNoticeEl = { hidden: true, focus: function () {} };
    vm.runInContext([
      extractFunction("syncCurrentSessionUI"),
      extractFunction("newChat"),
    ].join("\n\n"), h);

    await h.newChat();
    assert.equal(h.currentSessionId, 9);
    assert.equal(h.recheckSendBtn.hidden, true);
  });
});


describe("Reply-language saved-error message", function () {
  it("shows the structured 502 language message and clears the saved draft", async function () {
    const h = buildHarness();
    await h.handleSendFailure(
      new h.ApiError(
        502,
        "你的消息已保存。助手回复的语言不符合要求，该回复未保存。",
        "receive_reply_language_mismatch",
      ),
      7,
      "hello",
      5,
      true,
    );
    assert.equal(
      h.lastStatus.text,
      "你的消息已保存。助手回复的语言不符合要求，该回复未保存。",
    );
    assert.equal(h.inputEl.value, "");
    assert.equal(h.historyStates[7], true);
  });

  it("keeps a 422 language-conflict draft", async function () {
    const h = buildHarness();
    await h.handleSendFailure(
      new h.ApiError(
        422,
        "The request contains conflicting reply-language instructions.",
        "receive_reply_language_conflict",
      ),
      7,
      "hello",
      5,
      true,
    );
    assert.equal(h.inputEl.value, "draft");
  });
});
