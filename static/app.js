const requestInput = document.querySelector("#requestInput");
const charCount = document.querySelector("#charCount");
const planButton = document.querySelector("#planButton");
const runPanel = document.querySelector("#runPanel");
const reviewBox = document.querySelector("#reviewBox");
const resultText = document.querySelector("#resultText");
const resultTitle = document.querySelector("#resultTitle");
const runStatus = document.querySelector("#runStatus");
const specialistChips = document.querySelector("#specialistChips");
const profileGrid = document.querySelector("#profileGrid");
const feedbackInput = document.querySelector("#feedbackInput");
const errorPanel = document.querySelector("#errorPanel");

document.querySelector("#guide").addEventListener("click", () => document.querySelector("#help").showModal());

let activeThreadId = null;
const provider = document.querySelector("#provider");
const model = document.querySelector("#model");
const customModel = document.querySelector("#customModel");
const secret = document.querySelector("#visitorKey");
const tavilyKey = document.querySelector("#tavilyKey");
const smithKey = document.querySelector("#smithKey");
const clearKeys = () => { secret.value = tavilyKey.value = smithKey.value = ""; };
document.querySelector("#clearKeys").addEventListener("click", clearKeys);
const cloud = () => ["groq", "openai", "openrouter", "anthropic"].includes(provider.value);
const models = [...model.options];
function chooseProvider() {
  secret.value = "";
  customModel.value = "";
  tavilyKey.disabled = !cloud() && provider.value !== "auto";
  smithKey.disabled = provider.value === "ollama";
  document.querySelector("#secretBox").classList.toggle("hidden", !cloud());
  document.querySelector("#customModelBox").classList.toggle("hidden", !cloud());
  model.replaceChildren(...models.filter(option => option.dataset.provider === provider.value));
  model.disabled = model.options.length < 2;
  document.querySelector("#modeHelp").textContent = ({
    demo: "Try Singapore, Kyoto, Manali or Lucknow. Demo uses a saved guide and adds revisions as notes. No AI calls.",
    auto: "Uses the server configuration. Switch providers to use your own key.",
    ollama: "Uses the server’s local Ollama installation. No API key required."
  })[provider.value] || "Your key overrides the server key for this request. Changing provider clears this field, so re-enter the key after switching. A blank field uses an enabled server key. Provider fees may apply.";
}
provider.addEventListener("change", chooseProvider);
window.addEventListener("pagehide", clearKeys);
chooseProvider();

requestInput.addEventListener("input", () => {
  charCount.textContent = `${requestInput.value.length} / 4000`;
});

document.querySelectorAll("[data-prompt]").forEach((button) => {
  button.addEventListener("click", () => {
    requestInput.value = button.dataset.prompt;
    requestInput.dispatchEvent(new Event("input"));
    requestInput.focus();
  });
});

function setBusy(button, busy, label) {
  provider.disabled = secret.disabled = busy;
  customModel.disabled = busy;
  tavilyKey.disabled = busy || (!cloud() && provider.value !== "auto");
  smithKey.disabled = busy || provider.value === "ollama";
  model.disabled = busy || model.options.length < 2;
  for (const control of [planButton, ...reviewBox.querySelectorAll("button")]) control.disabled = busy;
  if (label) button.dataset.originalLabel ??= button.textContent;
  button.textContent = busy ? label : button.dataset.originalLabel || button.textContent;
}

function showError(message) {
  (activeThreadId && !reviewBox.classList.contains("hidden") ? reviewBox : planButton.closest(".composer")).after(errorPanel);
  errorPanel.textContent = message;
  errorPanel.classList.remove("hidden");
  errorPanel.scrollIntoView({block:"nearest"});
}

function clearError() {
  errorPanel.classList.add("hidden");
  errorPanel.textContent = "";
}

function renderRun(data) {
  const rows = document.querySelector("#traceRows");
  if (activeThreadId !== data.thread_id) rows.replaceChildren();
  feedbackInput.value = "";
  activeThreadId = data.thread_id;
  const trace = data.trace;
  const section = document.createElement("section");
  const heading = document.createElement("strong");
  const action = trace.operation === "create_plan" ? "Planning" : data.approved ? "Approval" : "Revision";
  heading.textContent = action + (trace.offline ? " · Local Ollama" : "") + " · " + trace.ms + " ms · " + data.llm_calls + " model calls";
  const stats = document.createElement("small");
  const total = trace.events.reduce((sum, e) => sum + (e.input_tokens || 0) + (e.output_tokens || 0), 0);
  const first = trace.events.find(e => e.first_delta_ms != null);
  stats.textContent = "Trace " + trace.id.slice(0, 12) +
    (total ? " · " + total + " reported tokens" : "") +
    (first ? " · First text in " + first.first_delta_ms + " ms" : "");
  section.append(heading, stats);
  for (const event of trace.events) {
    const row = document.createElement("div");
    row.className = "trace-row";
    row.dataset.status = event.status;
    const label = document.createElement("span");
    label.textContent = event.name + (event.provider ? " / " + event.provider : "") + " · " + event.status;
    const timing = document.createElement("span");
    const tokens = (event.input_tokens || 0) + (event.output_tokens || 0);
    timing.textContent = (tokens ? tokens + " tokens · " : "") + event.ms + " ms";
    row.append(label, timing);
    section.append(row);
  }
  rows.append(section);
  const degraded = rows.querySelector('[data-status="failed"], [data-status="fallback"]');
  document.querySelector("#traceSummary").textContent = degraded
    ? "Planning activity · Some sources unavailable" : "Planning activity · " + heading.textContent;
  runPanel.classList.remove("hidden");
  runStatus.textContent = data.requires_review ? "DRAFT READY" : "RUN COMPLETE";
  resultTitle.textContent = data.requires_review ? "Review the proposed journey" : "Final travel plan";
  if (data.guardrail?.allowed === false) {
    runStatus.textContent = "TRIP REQUEST";
    resultTitle.textContent = "Please adjust your request";
  }
  const answer = data.answer || "No response was generated.";
  if (window.marked && window.DOMPurify) {
    resultText.innerHTML = DOMPurify.sanitize(marked.parse(answer), {FORBID_TAGS:["form","input","button","img","style","iframe","svg"], FORBID_ATTR:["id","name","style"]});
  } else {
    resultText.textContent = answer;
  }

  specialistChips.replaceChildren();
  (data.specialists || []).forEach((name) => {
    const chip = document.createElement("span");
    chip.textContent = name;
    specialistChips.appendChild(chip);
  });

  profileGrid.replaceChildren();
  Object.entries(data.profile || {}).forEach(([key, value]) => {
    if (!value || (Array.isArray(value) && value.length === 0)) return;
    const item = document.createElement("div");
    const label = document.createElement("small");
    const content = document.createElement("strong");
    label.textContent = key.replaceAll("_", " ");
    content.textContent = Array.isArray(value) ? value.join(", ") : value;
    item.append(label, content);
    profileGrid.appendChild(item);
  });

  document.querySelector("#reviseButton").textContent = provider.value === "demo" ? "Add planning note" : "Revise with feedback";
  reviewBox.classList.toggle("hidden", !data.requires_review);
  runPanel.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function requestJson(url, options) {
  function optionalKey(header, field, prefix = "") {
    const value = field.value.trim();
    if (!value) return;
    if (!window.isSecureContext) throw new Error("Use HTTPS to send API keys.");
    if (!/^[!-~]{1,512}$/.test(value)) throw new Error("Check the API key format.");
    options.headers[header] = prefix + value;
  }
  if (cloud()) optionalKey("Authorization", secret, "Bearer ");
  if (cloud() || provider.value === "auto") optionalKey("X-Tavily-Key", tavilyKey);
  if (provider.value !== "ollama") optionalKey("X-LangSmith-Key", smithKey);
  options.headers["X-Provider"] = provider.value;
  const chosenModel = customModel.value.trim() || model.value;
  if (customModel.value.trim() && !/^[A-Za-z0-9][A-Za-z0-9._:/+-]{0,127}$/.test(chosenModel)) {
    throw new Error("Check the custom model name.");
  }
  options.headers["X-Model"] = chosenModel;
  options.redirect = "error";
  const id = crypto.randomUUID();
  const panel = document.querySelector("#liveActivity");
  const lines = document.querySelector("#liveLines");
  const title = document.querySelector("#liveTitle");
  (url.endsWith("/review") ? reviewBox : planButton.closest(".workspace")).after(panel);
  panel.classList.remove("hidden");
  panel.open = true;
  panel.scrollIntoView({block: "nearest"});
  lines.textContent = "Waiting for the server…";
  title.textContent = "Live activity · " + id.slice(0, 8);
  const preview = document.createElement("article");
  preview.className = "stream-preview hidden";
  panel.before(preview);
  lines.textContent = "";
  options.headers["X-Run-ID"] = id;
  try {
    const response = await fetch(url + "/stream", options);
    if (!response.ok) {
      const error = await response.json();
      throw new Error(typeof error.detail === "string" ? error.detail : "Check your trip details.");
    }
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    while (true) {
      const {value, done} = await reader.read();
      if (done) throw new Error("The response ended early. Please retry.");
      buffer += value;
      const records = buffer.split("\n");
      buffer = records.pop();
      for (const line of records) {
        if (!line.trim()) continue;
        const {type, data} = JSON.parse(line);
        if (type === "result") return data;
        if (type === "error") throw new Error(data);
        if (type === "reset") preview.replaceChildren();
        if (type === "delta") {
          preview.classList.remove("hidden");
          preview.append(document.createTextNode(data));
          preview.scrollTop = preview.scrollHeight;
        }
        if (type === "activity") {
          const {step, ...fields} = data;
          lines.append(document.createTextNode(step + "  " +
            Object.entries(fields).map(([k,v]) => k + "=" + v).join("  ") + "\n"));
          lines.scrollTop = lines.scrollHeight;
        }
      }
    }
  } finally {
    preview.remove();
    title.textContent = "Activity log · " + id.replaceAll("-", "").slice(0, 12);
  }
}

planButton.addEventListener("click", async () => {
  const message = requestInput.value.trim();
  if (!message) return showError("Describe a trip before starting the agent graph.");

  clearError();
  setBusy(planButton, true, "Planning…");
  try {
    const data = await requestJson("/api/plans", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });
    renderRun(data);
  } catch (error) {
    showError(error.message);
  } finally {
    setBusy(planButton, false);
  }
});

async function submitReview(approved, button) {
  if (!activeThreadId) return showError("No active planning thread was found.");
  const feedback = feedbackInput.value.trim();
  if (!approved && !feedback) return showError("Add feedback before requesting a revision.");

  clearError();
  setBusy(button, true, approved ? "Finalizing…" : "Revising…");
  try {
    const data = await requestJson(`/api/plans/${activeThreadId}/review`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ approved, feedback }),
    });
    renderRun(data);
  } catch (error) {
    showError(error.message);
  } finally {
    setBusy(button, false);
  }
}

document.querySelector("#approveButton").addEventListener("click", (event) => submitReview(true, event.currentTarget));
document.querySelector("#reviseButton").addEventListener("click", (event) => submitReview(false, event.currentTarget));

