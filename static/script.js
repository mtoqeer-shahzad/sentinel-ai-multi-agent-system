
// =====================================================
// GLOBAL STATE
// =====================================================

let currentThreadId = localStorage.getItem("travel_thread_id") || null;
let latestAnswerMarkdown = "";
let waitingForApproval = false;

let markdownLibrariesPromise = null;

const AGENT_LABELS = {
  flight_agent: "✈️ Flight Agent",
  hotel_agent: "🏨 Hotel Agent",
  weather_agent: "🌦️ Weather Agent",
  budget_agent: "💰 Budget Agent",
  itinerary_agent: "🗓️ Itinerary Agent"
};


// =====================================================
// LOAD MARKDOWN LIBRARIES AUTOMATICALLY
// =====================================================

function loadExternalScript(src) {
  return new Promise((resolve, reject) => {
    const existing = [...document.scripts].find(
      script => script.src === src
    );

    if (existing) {
      if (existing.dataset.loaded === "true") {
        resolve();
        return;
      }

      existing.addEventListener("load", resolve, { once: true });
      existing.addEventListener(
        "error",
        () => reject(new Error("Could not load " + src)),
        { once: true }
      );

      return;
    }

    const script = document.createElement("script");

    script.src = src;
    script.async = true;

    script.onload = () => {
      script.dataset.loaded = "true";
      resolve();
    };

    script.onerror = () => {
      reject(new Error("Could not load " + src));
    };

    document.head.appendChild(script);
  });
}


async function ensureMarkdownLibraries() {
  if (
    typeof marked !== "undefined" &&
    typeof DOMPurify !== "undefined"
  ) {
    return true;
  }

  if (!markdownLibrariesPromise) {
    markdownLibrariesPromise = (async () => {
      if (typeof marked === "undefined") {
        await loadExternalScript(
          "https://cdn.jsdelivr.net/npm/marked/marked.min.js"
        );
      }

      if (typeof DOMPurify === "undefined") {
        await loadExternalScript(
          "https://cdnjs.cloudflare.com/ajax/libs/dompurify/3.2.6/purify.min.js"
        );
      }

      if (
        typeof marked === "undefined" ||
        typeof DOMPurify === "undefined"
      ) {
        throw new Error("Markdown libraries could not be initialized.");
      }

      return true;
    })().catch(error => {
      markdownLibrariesPromise = null;
      throw error;
    });
  }

  return markdownLibrariesPromise;
}


// =====================================================
// QUICK PROMPTS
// =====================================================

function setPrompt(text) {
  document.getElementById("userInput").value = text;
}


// =====================================================
// LOADING STATE
// =====================================================

function setLoading(isLoading, mode = "draft") {
  const sendBtn = document.getElementById("sendBtn");
  const btnText = document.getElementById("btnText");
  const btnLoader = document.getElementById("btnLoader");
  const approveBtn = document.getElementById("approveBtn");
  const reviseBtn = document.getElementById("reviseBtn");

  if (sendBtn) sendBtn.disabled = isLoading;
  if (approveBtn) approveBtn.disabled = isLoading;
  if (reviseBtn) reviseBtn.disabled = isLoading;

  if (btnText && btnLoader) {
    if (isLoading && mode === "draft") {
      btnText.classList.add("hidden");
      btnLoader.classList.remove("hidden");
    } else {
      btnText.classList.remove("hidden");
      btnLoader.classList.add("hidden");
    }
  }
}


// =====================================================
// ERROR HANDLING
// =====================================================

function showError(message) {
  const errorBox = document.getElementById("errorBox");

  if (!errorBox) {
    console.error(message);
    return;
  }

  errorBox.textContent = message;
  errorBox.classList.remove("hidden");

  errorBox.scrollIntoView({
    behavior: "smooth",
    block: "center"
  });
}


function hideError() {
  const errorBox = document.getElementById("errorBox");

  if (!errorBox) return;

  errorBox.classList.add("hidden");
  errorBox.textContent = "";
}


// =====================================================
// API RESPONSE HANDLING
// =====================================================

async function parseResponse(response) {
  let data;

  try {
    data = await response.json();
  } catch {
    throw new Error("The server returned an invalid response.");
  }

  if (!response.ok || !data.success) {
    throw new Error(
      data.error || `Request failed with status ${response.status}.`
    );
  }

  return data;
}


// =====================================================
// MARKDOWN RENDERING
// =====================================================

async function renderMarkdown(element, markdown) {
  if (!element) {
    throw new Error("Result container was not found.");
  }

  const content = typeof markdown === "string"
    ? markdown
    : String(markdown ?? "");

  if (!content.trim()) {
    element.innerHTML = `
      <p class="empty-result">
        No travel information was returned.
      </p>
    `;
    return;
  }

  // Ensure both libraries are available.
  await ensureMarkdownLibraries();

  // Parse Markdown including GitHub Flavored Markdown tables.
  const parsedHTML = marked.parse(content, {
    gfm: true,
    breaks: true,
    async: false
  });

  // Sanitize generated HTML before inserting it into the page.
  const safeHTML = DOMPurify.sanitize(parsedHTML, {
    USE_PROFILES: {
      html: true
    }
  });

  element.innerHTML = safeHTML;
}


// =====================================================
// SUPERVISOR WORKFLOW
// =====================================================

function showWorkflow(data) {
  const section = document.getElementById("workflowSection");
  const reasoning = document.getElementById("supervisorReasoning");
  const chips = document.getElementById("agentChips");
  const guardrailBadge = document.getElementById("guardrailBadge");

  if (!section || !reasoning || !chips || !guardrailBadge) return;

  reasoning.textContent =
    data.supervisor_reasoning || "Supervisor routing completed.";

  chips.innerHTML = "";

  (data.selected_agents || []).forEach(agent => {
    const chip = document.createElement("span");

    chip.className = "agent-chip";
    chip.textContent = AGENT_LABELS[agent] || agent;

    chips.appendChild(chip);
  });

  if (data.guardrail_allowed === false) {
    guardrailBadge.textContent = "Guardrail blocked";
    guardrailBadge.classList.add("blocked");
  } else {
    guardrailBadge.textContent = "Guardrail passed";
    guardrailBadge.classList.remove("blocked");
  }

  section.classList.remove("hidden");
}


// =====================================================
// DISPLAY TRAVEL RESULT
// =====================================================

async function showResult(answer, threadId, isDraft = false) {
  latestAnswerMarkdown = answer || "";

  const resultSection = document.getElementById("resultSection");
  const resultBox = document.getElementById("resultBox");
  const threadInfo = document.getElementById("threadInfo");
  const resultTitle = document.getElementById("resultTitle");

  if (!resultSection || !resultBox) {
    throw new Error("Travel result section was not found.");
  }

  // Render actual Markdown instead of showing raw Markdown text.
  await renderMarkdown(resultBox, latestAnswerMarkdown);

  if (threadInfo) {
    threadInfo.textContent = `Thread ID: ${threadId || "-"}`;
  }

  if (resultTitle) {
    resultTitle.textContent = isDraft
      ? "Draft Travel Plan"
      : "Your Final AI Travel Plan";
  }

  resultSection.classList.remove("hidden");

  resultSection.scrollIntoView({
    behavior: "smooth",
    block: "start"
  });
}


// =====================================================
// HUMAN APPROVAL UI
// =====================================================

function showApproval(data) {
  waitingForApproval = true;

  const section = document.getElementById("approvalSection");
  const approvalRequest = document.getElementById("approvalRequest");

  if (!section || !approvalRequest) return;

  approvalRequest.textContent =
    data.approval_request ||
    "Approve the draft or provide feedback before the final plan is generated.";

  section.classList.remove("hidden");
}


function hideApproval() {
  waitingForApproval = false;

  const section = document.getElementById("approvalSection");
  const feedback = document.getElementById("approvalFeedback");

  if (section) section.classList.add("hidden");
  if (feedback) feedback.value = "";
}


// =====================================================
// RESET COMPLETED TRAVEL SESSION
// =====================================================

function clearTravelSession() {
  currentThreadId = null;

  localStorage.removeItem("travel_thread_id");

  waitingForApproval = false;
}


// =====================================================
// SEND TRAVEL REQUEST
// =====================================================

async function sendMessage() {
  hideError();

  if (waitingForApproval) {
    showError(
      "Please approve or revise the current draft before starting another plan."
    );
    return;
  }

  const input = document.getElementById("userInput");

  if (!input) {
    showError("Travel input field was not found.");
    return;
  }

  const message = input.value.trim();

  if (!message) {
    showError("Please enter your travel request first.");
    return;
  }

  if (
    typeof crypto === "undefined" ||
    typeof crypto.randomUUID !== "function"
  ) {
    showError("Your browser does not support secure session IDs.");
    return;
  }

  // Every new request gets a fresh LangGraph thread.
  const newThreadId = crypto.randomUUID();

  currentThreadId = newThreadId;

  localStorage.setItem("travel_thread_id", currentThreadId);

  setLoading(true, "draft");

  try {
    const response = await fetch("/api/travel", {
      method: "POST",

      headers: {
        "Content-Type": "application/json"
      },

      body: JSON.stringify({
        message: message,
        thread_id: currentThreadId
      })
    });

    const data = await parseResponse(response);

    currentThreadId = data.thread_id;

    localStorage.setItem("travel_thread_id", currentThreadId);

    showWorkflow(data);

    if (data.requires_approval) {
      await showResult(
        data.itinerary || data.answer,
        data.thread_id,
        true
      );

      showApproval(data);

    } else {
      hideApproval();

      await showResult(
        data.answer,
        data.thread_id,
        false
      );

      clearTravelSession();
    }

  } catch (error) {
    // Preserve thread ID if LangGraph saved a checkpoint.
    showError(error.message);

    console.error("TRAVEL REQUEST ERROR:", error);

  } finally {
    setLoading(false, "draft");
  }
}


// =====================================================
// HUMAN APPROVAL / REVISION
// =====================================================

async function submitApproval(approved) {
  hideError();

  if (!currentThreadId || !waitingForApproval) {
    showError("There is no draft waiting for approval.");
    return;
  }

  const feedbackInput = document.getElementById("approvalFeedback");

  const feedback = feedbackInput
    ? feedbackInput.value.trim()
    : "";

  if (!approved && !feedback) {
    showError(
      "Please enter revision feedback before requesting changes."
    );

    if (feedbackInput) feedbackInput.focus();

    return;
  }

  setLoading(true, "approval");

  try {
    const response = await fetch("/api/travel/approve", {
      method: "POST",

      headers: {
        "Content-Type": "application/json"
      },

      body: JSON.stringify({
        thread_id: currentThreadId,
        approved: approved,
        feedback: feedback
      })
    });

    const data = await parseResponse(response);

    currentThreadId = data.thread_id;

    showWorkflow(data);

    // Support another approval request if backend returns one.
    if (data.requires_approval) {
      await showResult(
        data.itinerary || data.answer,
        data.thread_id,
        true
      );

      showApproval(data);

    } else {
      hideApproval();

      await showResult(
        data.answer,
        data.thread_id,
        false
      );

      clearTravelSession();
    }

  } catch (error) {
    // Preserve thread ID for retry.
    showError(error.message);

    console.error("APPROVAL ERROR:", error);

  } finally {
    setLoading(false, "approval");
  }
}


// =====================================================
// COPY TRAVEL PLAN
// =====================================================

async function copyResult() {
  const resultBox = document.getElementById("resultBox");

  if (!resultBox) {
    showError("Travel result was not found.");
    return;
  }

  const text = resultBox.innerText;

  if (!text.trim()) {
    showError("No travel plan available to copy.");
    return;
  }

  try {
    await navigator.clipboard.writeText(text);

    const copyBtn = document.querySelector(".copy-btn");

    if (!copyBtn) return;

    const oldText = copyBtn.textContent;

    copyBtn.textContent = "Copied!";

    setTimeout(() => {
      copyBtn.textContent = oldText;
    }, 1400);

  } catch (error) {
    console.error("COPY ERROR:", error);
    showError("Could not copy result.");
  }
}


// =====================================================
// DOWNLOAD TRAVEL PLAN AS PDF
// =====================================================

function downloadPDF() {
  const pdfContent = document.getElementById("pdfContent");

  if (!latestAnswerMarkdown || !pdfContent) {
    showError("No travel plan available to download.");
    return;
  }

  if (typeof html2pdf === "undefined") {
    showError(
      "PDF library is unavailable. Please check your internet connection."
    );
    return;
  }

  const downloadBtn = document.querySelector(".download-btn");

  const oldText = downloadBtn
    ? downloadBtn.textContent
    : "Download PDF";

  if (downloadBtn) {
    downloadBtn.textContent = "Preparing PDF...";
    downloadBtn.disabled = true;
  }

  const options = {
    margin: 0.5,

    filename: "ai-travel-plan.pdf",

    image: {
      type: "jpeg",
      quality: 0.98
    },

    html2canvas: {
      scale: 2,
      useCORS: true,
      backgroundColor: "#ffffff"
    },

    jsPDF: {
      unit: "in",
      format: "a4",
      orientation: "portrait"
    },

    pagebreak: {
      mode: ["css", "legacy"]
    }
  };

  html2pdf()
    .set(options)
    .from(pdfContent)
    .save()

    .then(() => {
      if (downloadBtn) {
        downloadBtn.textContent = oldText;
        downloadBtn.disabled = false;
      }
    })

    .catch(error => {
      console.error("PDF ERROR:", error);

      if (downloadBtn) {
        downloadBtn.textContent = oldText;
        downloadBtn.disabled = false;
      }

      showError("Could not download PDF.");
    });
}


// =====================================================
// KEYBOARD SHORTCUT
// =====================================================

document.addEventListener("keydown", function(event) {
  if (event.ctrlKey && event.key === "Enter") {
    event.preventDefault();
    sendMessage();
  }
});
