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

let activeThreadId = null;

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
  button.disabled = busy;
  if (label) button.dataset.originalLabel ??= button.textContent;
  button.textContent = busy ? label : button.dataset.originalLabel || button.textContent;
}

function showError(message) {
  errorPanel.textContent = message;
  errorPanel.classList.remove("hidden");
}

function clearError() {
  errorPanel.classList.add("hidden");
  errorPanel.textContent = "";
}

function renderRun(data) {
  activeThreadId = data.thread_id;
  runPanel.classList.remove("hidden");
  runStatus.textContent = data.requires_review ? "DRAFT READY" : "RUN COMPLETE";
  resultTitle.textContent = data.requires_review ? "Review the proposed journey" : "Final travel plan";
  const answer = data.answer || "No response was generated.";
  if (window.marked && window.DOMPurify) {
    resultText.innerHTML = DOMPurify.sanitize(marked.parse(answer));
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

  reviewBox.classList.toggle("hidden", !data.requires_review);
  runPanel.scrollIntoView({ behavior: "smooth", block: "start" });
}

async function requestJson(url, options) {
  const response = await fetch(url, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.detail || "The request failed.");
  return payload;
}

planButton.addEventListener("click", async () => {
  const message = requestInput.value.trim();
  if (!message) return showError("Describe a trip before starting the agent graph.");

  clearError();
  setBusy(planButton, true, "Agents are working…");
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

