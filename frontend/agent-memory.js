"use strict";

// Selection is a draft for the next chat. A saved chat's assignment is immutable.
function createAgentMemoryControls({request, getSessions, fetchMessages, isAPI}) {
  const el = id => document.getElementById(id);
  const mode = el("memoryMode"), agent = el("agentSelect"), dialog = el("agentDialog");
  const notice = el("agentNotice"), badge = el("memoryBadge"), hint = el("memoryHint");
  const source = el("importSession"), imports = el("importItems");
  const labels = {session: "Session only", disabled: "Memory off"};
  let config = null, busy = true, selectedChat = null, dialogAgent = null;
  let draft = "agent", loadId = 0;
  const api = async (path, method = "GET", body) => {
    const options = {method};
    if (body) {
      options.headers = {"Content-Type": "application/json"};
      options.body = JSON.stringify(body);
    }
    return (await request("/api/agents" + path, options)).json();
  };
  const showError = e => { notice.textContent = e.message; };

  function updateModel() {
    if (!config) return;
    const apiAvailable = isAPI();
    mode.querySelector('[value="agent"]').disabled = !apiAvailable;
    mode.value = config.locked_mode || (draft === "agent" && !apiAvailable ? "session" : draft);
    const shared = mode.value === "agent";
    el("agentControls").hidden = !shared;
    el("agentActions").hidden = !config.can_manage;
    mode.disabled = busy || !!config.locked_mode;
    agent.disabled = busy || !!config.locked_agent_id;
    el("newAgent").disabled = el("manageAgent").disabled = busy;
    hint.textContent = (config.locked_mode ? "Experiment locked. " : "") +
      (shared ? apiAvailable
        ? "API chats can recall this learner’s teaching, even after a chat is deleted."
        : "Choose an API model to use agent memory."
       : mode.value === "session" ? "Teaching stays in this chat."
       : "Chat saved. Replies use only your current message.");
  }
  async function load() {
    el("memoryControls").hidden = false;
    try {
      config = await api("");
      agent.replaceChildren(...config.agents.map(a => new Option(a.name, a.id)));
      updateModel();
    } catch (err) {
      config = null;
      mode.disabled = true;
      hint.textContent = "Memory settings unavailable. Reload before creating a chat.";
    }
  }
  function assignment() {
    if (!config) throw new Error(hint.textContent);
    const payload = {memory_mode: mode.value};
    if (mode.value === "agent") {
      if (!isAPI() || !agent.value) throw new Error("Select an API model and a learner.");
      payload.agent_id = Number(agent.value);
    }
    return payload;
  }
  function incompatible(s) {
    return !!(s && config && config.locked_mode &&
      ((s.memory_mode || "session") !== config.locked_mode ||
        (config.locked_agent_id && s.agent_id !== config.locked_agent_id)));
  }
  function showCurrent(s) {
    badge.hidden = !s;
    if (!s) { selectedChat = null; return; }
    const key = s.memory_mode || "session";
    badge.textContent = s.agent_name ? "Agent · " + s.agent_name : labels[key];
    if (incompatible(s))
      badge.textContent += " · Read only";
    if (selectedChat === s.id) return;
    selectedChat = s.id;
    if (s.agent_id && !incompatible(s)) agent.value = String(s.agent_id);
    if (!s.legacy_memory) draft = key;
    updateModel();
  }
  mode.addEventListener("change", () => { draft = mode.value; updateModel(); });
  function open(create) {
    notice.textContent = "";
    dialogAgent = Number(agent.value);
    el("agentDialogTitle").textContent = create ? "New learner" : agent.selectedOptions[0].text;
    el("newAgentForm").hidden = !create;
    el("agentDetails").hidden = create;
    el("agentName").value = "";
    dialog.showModal();
    if (create) el("agentName").focus();
  }
  el("closeAgent").onclick = () => dialog.close();
  dialog.onclose = () => { loadId++; dialogAgent = null; };
  el("newAgent").onclick = () => open(true);
  el("newAgentForm").onsubmit = async event => {
    event.preventDefault();
    const name = el("agentName").value.trim();
    if (!name) { notice.textContent = "Enter a name."; return; }
    const button = el("newAgentForm").querySelector("button");
    button.disabled = true;
    try {
      const a = await api("", "POST", {name});
      agent.add(new Option(a.name, a.id));
      agent.value = String(a.id);
      dialog.close();
      hint.textContent = "Click + New Chat to start teaching " + a.name + ".";
    } catch (err) { showError(err); }
    finally { button.disabled = false; }
  };
  function card(text, meta, action, handler) {
    const row = document.createElement("article");
    const info = document.createElement("small"), content = document.createElement("p");
    info.textContent = meta;
    content.textContent = text;
    row.append(info, content);
    if (action) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = action;
      button.onclick = async () => {
        button.disabled = true;
        try { await handler(); } catch (e) { showError(e); }
        finally { button.disabled = false; }
      };
      row.append(button);
    }
    return row;
  }
  async function inspect() {
    const id = dialogAgent;
    const facts = await api("/" + id + "/memory");
    if (dialogAgent !== id) return;
    const active = facts.filter(f => f.status === "active").length;
    notice.textContent = active + " active · " + (facts.length - active) + " inactive";
    el("memoryItems").replaceChildren(...facts.map(f => card(
      f.text, f.status + " · " + f.kind + " · Chat " + f.session_id + " · Message " +
        f.message_id + " · " + new Date(f.learned_at + "Z").toLocaleString(),
      "Forget", async () => {
        if (!confirm("Stop recalling this entry? The transcript will remain.")) return;
        await api("/" + id + "/memory/" + f.id, "DELETE");
        await inspect();
      })));
  }
  el("manageAgent").onclick = () => {
    open(false);
    el("memoryItems").replaceChildren();
    imports.replaceChildren();
    el("memoryImport").open = false;
    const legacy = getSessions().filter(s => s.legacy_memory);
    el("memoryImport").hidden = !legacy.length;
    source.replaceChildren(new Option("Choose a conversation", ""),
      ...legacy.map(s => new Option("#" + s.id + " " + s.title, s.id)));
    inspect().catch(showError);
  };
  source.onchange = async () => {
    const generation = ++loadId, sid = Number(source.value), id = dialogAgent;
    imports.replaceChildren();
    if (!sid) return;
    try {
      const messages = await fetchMessages(sid);
      if (generation !== loadId || id !== dialogAgent) return;
      for (const m of messages) {
        if (m.role !== "user" || m.interaction_mode_snapshot !== "receive_teaching" ||
            /[?？]/.test(m.content)) continue;
        imports.append(card(m.content, "Message " + m.id, "Import", async () => {
          if (!confirm("Confirm this is your teaching. It may be sent to the API in this learner’s future chats.")) return;
          await api("/" + id + "/import", "POST",
            {session_id: sid, message_id: m.id, excerpt: m.content});
          await inspect();
        }));
      }
      if (!imports.children.length) imports.textContent = "No eligible teaching found.";
    } catch (e) { showError(e); }
  };
  el("resetAgent").onclick = async () => {
    if (!confirm("Stop recalling all teaching for this learner? Chat transcripts will remain.")) return;
    try { await api("/" + dialogAgent + "/reset", "POST"); await inspect(); }
    catch (e) { showError(e); }
  };
  return {load, showCurrent, assignment, updateModel, incompatible,
    setBusy(value) { busy = value; updateModel(); }};
}
