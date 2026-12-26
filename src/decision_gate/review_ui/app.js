// The reviewer page. It is a plain client of /v1/reviews: claim, release, resolve.
// Behind an authenticating proxy (DGATE_REVIEWER_HEADER) the API says who is signed in,
// and the page uses that name instead of asking for one.
//
// On a human item the model's answer stays hidden until the reviewer asks for it, and
// asking goes through the API, which records it: the label is then known to have been given
// with the answer in view. With DGATE_REVIEW_WITHHOLD_ANSWERS the API doesn't even send
// the answer until then.
//
// Inputs and model answers are untrusted text. Everything on the page is built with
// el() from text nodes; nothing here assigns HTML, and the page's policy forbids it.
"use strict";

const BACKLOG_POLL_MS = 15000;
const MAX_EXCLUDE = 200; // what one claim request accepts
const CLOCK_TOLERANCE_MS = 5000; // the Date header counts whole seconds, and may be cached

const $ = (id) => document.getElementById(id);

const state = {
  item: null, // the review item this reviewer holds
  question: null, // its question, at the version the decision was made under
  revealed: false, // the model's answer is on screen (and the API has recorded that)
  busy: false,
  skipped: new Set(), // item ids released here; claims leave them out
  clockOffsetMs: 0, // server clock minus this browser's clock
  signedIn: null, // the proxy's name for this person; null when the page asks for one
  signedOut: false, // a proxy is required and this request didn't come through it signed in
};

// --- Helpers ---------------------------------------------------------------------------

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(props)) {
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (name === "class") node.className = value;
    else if (value === true) node.setAttribute(name, "");
    else if (value !== false && value != null) node.setAttribute(name, String(value));
  }
  node.append(...children.flat(Infinity).filter((child) => child != null));
  return node;
}

// Storage only remembers conveniences, and can be blocked.
const remember = {
  get(key) {
    try {
      return localStorage.getItem(`dgate.${key}`);
    } catch {
      return null;
    }
  },
  set(key, value) {
    try {
      localStorage.setItem(`dgate.${key}`, value);
    } catch {
      /* not remembered */
    }
  },
};

class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function api(path, body) {
  let response;
  try {
    response = await fetch(path, {
      method: body === undefined ? "GET" : "POST",
      headers: body === undefined ? {} : { "content-type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
      cache: "no-store",
    });
  } catch {
    throw new ApiError(0, "Can't reach the API. Nothing was recorded; try again.");
  }
  const served = Date.parse(response.headers.get("date") ?? "");
  if (!Number.isNaN(served)) {
    const offset = served - Date.now();
    state.clockOffsetMs = Math.abs(offset) > CLOCK_TOLERANCE_MS ? offset : 0;
  }
  if (response.status === 204) return null;
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = data?.detail;
    const text = Array.isArray(detail) ? detail.map((d) => d.msg).join("; ") : detail;
    throw new ApiError(response.status, text || `The API answered ${response.status}.`);
  }
  return data;
}

const now = () => Date.now() + state.clockOffsetMs;

function duration(minutes) {
  if (minutes < 1) return "<1 min";
  if (minutes < 60) return `${Math.floor(minutes)} min`;
  if (minutes < 48 * 60) return `${Math.floor(minutes / 60)} h ${Math.floor(minutes % 60)} min`;
  return `${Math.floor(minutes / 1440)} days`;
}

function answerText(value) {
  if (value === true) return "Yes";
  if (value === false) return "No";
  return String(value);
}

const percent = (p) => `${(p * 100).toFixed(1)}%`;

function say(text, tone = "", action = null) {
  const box = $("message");
  box.className = tone;
  box.replaceChildren(el("p", {}, text));
  if (action) box.append(el("button", { type: "button", onclick: action.run }, action.label));
  box.hidden = !text;
}

// --- The queue panel --------------------------------------------------------------------

// Responses can arrive out of order; only the newest request's answer is drawn.
let backlogRequests = 0;

async function refreshBacklog() {
  const request = ++backlogRequests;
  const { queues } = await api("v1/reviews/backlog");
  if (request !== backlogRequests) return;
  const rows = queues.map((q) =>
    el(
      "tr",
      {},
      el(
        "td",
        {},
        `${q.question}@v${q.question_version}`,
        el("small", {}, `${q.tier} · oldest ${duration(q.oldest_waiting_minutes)}`),
      ),
      el("td", { class: "n" }, String(q.available)),
      el("td", { class: "n" }, String(q.claimed)),
      el("td", { class: q.overdue ? "n late" : "n" }, String(q.overdue)),
    ),
  );
  $("backlog").replaceChildren(
    rows.length
      ? el(
          "table",
          {},
          el(
            "thead",
            {},
            el(
              "tr",
              {},
              el("th", { scope: "col" }, "Queue"),
              el("th", { scope: "col", class: "n" }, "Free"),
              el("th", { scope: "col", class: "n" }, "Held"),
              el("th", { scope: "col", class: "n" }, "Late"),
            ),
          ),
          el("tbody", {}, rows),
        )
      : el("p", { class: "muted" }, "Nothing is waiting for a person."),
  );
  // A queue can hold items for questions that have left the catalog.
  for (const q of queues) addQuestion(q.question);
}

// After an action, the counts are a side read: they must not keep the item locked while
// they load, or a skip or answer given meanwhile is dropped. A failure waits for the poll.
function updateBacklog() {
  refreshBacklog().catch(() => {});
}

function addQuestion(id) {
  const select = $("question");
  if ([...select.options].some((option) => option.value === id)) return;
  select.append(el("option", { value: id }, id));
}

// --- The item ---------------------------------------------------------------------------

const reviewer = () => {
  if (state.signedOut) return "";
  return state.signedIn ?? $("reviewer").value.trim();
};

// The name field is fixed when the proxy supplies the name, and while a claim is held.
const nameLocked = () => state.signedIn !== null || state.signedOut || state.item !== null;

// On a human item the model's answer stays hidden: the person decides from scratch, and
// the model is then measured against what they say. A withheld answer isn't here to show.
const modelHidden = () =>
  state.item.decision.withheld || (state.item.tier === "human" && !state.revealed);

function likelyAnswers() {
  const set = state.item.decision.answer_set;
  if (!set || set.length === 0) return [];
  // A set of everything says nothing, and a set of one is the model's answer.
  if (state.question.kind === "choice" && set.length === state.question.options.length) return [];
  if (state.question.kind === "predicate" && set.length === 2) return [];
  if (set.length === 1 && modelHidden()) return [];
  return set;
}

function inputView(input) {
  if (input === null) {
    return el(
      "p",
      { class: "muted" },
      `This deployment doesn't store inputs. Look up decision ${state.item.decision_id} in the system that asked.`,
    );
  }
  const entries = Object.entries(input);
  if (!entries.length) return el("p", { class: "muted" }, "The input was empty.");
  return el(
    "dl",
    {},
    entries.map(([key, value]) => [
      el("dt", {}, key),
      el(
        "dd",
        {},
        value !== null && typeof value === "object"
          ? el("pre", {}, JSON.stringify(value, null, 2))
          : answerText(value),
      ),
    ]),
  );
}

function modelView() {
  const { decision } = state.item;
  if (modelHidden()) {
    return el(
      "div",
      { id: "model" },
      el(
        "p",
        { class: "muted" },
        "Hidden so it doesn't sway you: your answer is what the model is measured against. ",
        el("button", { type: "button", class: "link", id: "reveal", onclick: reveal }, "Show it"),
        " (recorded with your answer)",
      ),
    );
  }
  const sure =
    decision.calibrated_confidence === null
      ? `${percent(decision.confidence)} confident (not calibrated)`
      : `${percent(decision.calibrated_confidence)} likely to be right`;
  return el(
    "div",
    { id: "model" },
    el("p", {}, el("strong", {}, answerText(decision.answer)), ` · ${sure}`),
    el("p", { class: "muted" }, `${decision.backend} ${decision.model_version}`),
    decision.routing_reason
      ? el("p", { class: "muted" }, `Why a person: ${decision.routing_reason}`)
      : null,
  );
}

function optionsView(choices, likely, startAt) {
  return el(
    "div",
    { class: "options" },
    choices.map((value, i) => {
      const index = startAt + i;
      return el(
        "label",
        { class: likely ? "option likely" : "option" },
        // The index, not the text: options are typed (true is not "true").
        el("input", { type: "radio", name: "answer", value: index, required: true }),
        el("span", {}, answerText(value)),
        index < 9 ? el("kbd", {}, String(index + 1)) : null,
      );
    }),
  );
}

// The order answers are offered in: the likely ones first, then the rest as declared.
function choices() {
  const all = state.question.kind === "predicate" ? [true, false] : state.question.options;
  const likely = likelyAnswers();
  return [...all.filter((v) => likely.includes(v)), ...all.filter((v) => !likely.includes(v))];
}

function answerView() {
  const { question } = state;
  if (question.kind === "score") {
    const range = `${question.min_value} to ${question.max_value}`;
    return el(
      "fieldset",
      { id: "answer" },
      el("legend", {}, "Your answer"),
      el(
        "div",
        { class: "number" },
        el("input", {
          type: "number",
          name: "score",
          "aria-label": "Your answer",
          min: question.min_value,
          max: question.max_value,
          step: "any",
          required: true,
        }),
        modelHidden()
          ? null
          : el(
              "button",
              { type: "button", id: "use-model", onclick: useModelScore },
              `Use the model's ${answerText(state.item.decision.answer)}`,
            ),
        el("span", { class: "muted" }, `${range}; within ${question.tolerance} counts as right`),
      ),
    );
  }
  const ordered = choices();
  const likely = likelyAnswers().length;
  if (!likely) {
    return el(
      "fieldset",
      { id: "answer" },
      el("legend", {}, "Your answer"),
      optionsView(ordered, false, 0),
    );
  }
  return el(
    "fieldset",
    { id: "answer" },
    el("legend", {}, "Likely answers (the model can't rule these out)"),
    optionsView(ordered.slice(0, likely), true, 0),
    ordered.length > likely ? el("h3", {}, "Other answers") : null,
    ordered.length > likely ? optionsView(ordered.slice(likely), false, likely) : null,
  );
}

function renderItem() {
  const { item, question } = state;
  document.body.classList.toggle("working", item !== null);
  // The claim belongs to this name until the item is done.
  $("reviewer").disabled = nameLocked();
  if (item === null) {
    $("item").replaceChildren();
    updateControls();
    return;
  }
  const form = question
    ? el(
        "form",
        { id: "form", onsubmit: submit },
        el("h3", {}, "What the model said"),
        modelView(),
        answerView(),
        el(
          "label",
          { class: "note" },
          "Note (optional)",
          el("textarea", { name: "note", maxlength: 1000, rows: 2 }),
        ),
        el(
          "div",
          { class: "actions" },
          el("button", { type: "submit", class: "primary", id: "record" }, "Record answer"),
          el("button", { type: "button", id: "skip", onclick: skip }, "Skip"),
        ),
      )
    : el(
        "div",
        {},
        el(
          "p",
          {},
          "This question is no longer in the catalog, so an answer can't be checked or recorded.",
        ),
        el("button", { type: "button", id: "skip", onclick: skip }, "Skip"),
      );
  $("item").replaceChildren(
    el(
      "div",
      { class: "facts" },
      el("span", { class: "id" }, `${item.question}@v${item.question_version}`),
      el("span", { class: "tier" }, item.tier),
      el("span", { id: "due" }),
      el("span", { id: "lease" }),
      el("button", { type: "button", class: "link", id: "renew", onclick: renew }, "Keep it longer"),
    ),
    el("p", { class: "prompt", tabindex: -1 }, question ? question.prompt : item.question),
    el("h3", {}, "Input"),
    inputView(item.decision.input),
    form,
  );
  tick();
  updateControls();
}

// Ask the API for the model's answer, which records that this reviewer saw it, then redraw
// the parts that show it, keeping what the reviewer picked or typed.
function reveal() {
  return exclusive(async () => {
    const form = $("form");
    const picked = form.elements.answer ? pickedAnswer() : undefined;
    const typed = form.elements.score?.value;
    let item;
    try {
      item = await api(`v1/reviews/${state.item.id}/reveal`, { reviewer: reviewer() });
    } catch (error) {
      await lost(error);
      return;
    }
    state.item = item;
    state.revealed = true;
    $("model").replaceWith(modelView());
    $("answer").replaceWith(answerView());
    if (picked !== undefined) pick(choices().indexOf(picked));
    if (typed) form.elements.score.value = typed;
  });
}

function useModelScore() {
  $("form").elements.score.value = state.item.decision.answer;
}

function pick(index) {
  const radio = document.querySelector(`input[name="answer"][value="${index}"]`);
  if (radio) {
    radio.checked = true;
    radio.focus();
  }
}

function pickedAnswer() {
  const radio = document.querySelector('input[name="answer"]:checked');
  return radio ? choices()[Number(radio.value)] : undefined;
}

function tick() {
  const { item } = state;
  if (!item) return;
  const toDue = (Date.parse(item.due_at) - now()) / 60000;
  $("due").textContent = toDue >= 0 ? `due in ${duration(toDue)}` : `late by ${duration(-toDue)}`;
  $("due").className = toDue >= 0 ? "" : "late";
  const left = Math.ceil((Date.parse(item.claim_expires_at) - now()) / 1000);
  $("lease").textContent =
    left > 0
      ? `yours for ${Math.floor(left / 60)}:${String(left % 60).padStart(2, "0")}`
      : "your claim ran out: someone else can take this item";
  $("lease").className = left > 60 ? "" : "late";
}

// --- Actions ----------------------------------------------------------------------------

function updateControls() {
  $("next").disabled = state.busy || state.item !== null || !reviewer();
  for (const id of ["record", "skip", "renew", "reveal"]) if ($(id)) $(id).disabled = state.busy;
}

// One action at a time, so a double click can't claim or record twice.
async function exclusive(action) {
  if (state.busy) return;
  state.busy = true;
  updateControls();
  try {
    await action();
  } catch (error) {
    if (!(error instanceof ApiError)) throw error;
    say(error.message, "bad");
  } finally {
    state.busy = false;
    updateControls();
  }
}

async function show(item) {
  let question = null;
  if (item) {
    try {
      const id = encodeURIComponent(item.question);
      question = await api(`v1/questions/${id}?version=${item.question_version}`);
    } catch (error) {
      if (error.status !== 404) throw error;
    }
  }
  state.item = item;
  state.question = question;
  // Someone who already revealed this item (before a skip or a reload) has seen it.
  state.revealed = Boolean(item && item.revealed_by.includes(reviewer()));
  renderItem();
  if (item) {
    window.scrollTo(0, 0);
    document.querySelector(".prompt").focus({ preventScroll: true });
  }
}

// `before` is what just happened, so an empty queue doesn't wipe it off the screen.
async function claimNext(before = "") {
  const found = await api("v1/reviews/claim", {
    reviewer: reviewer(),
    question: $("question").value || null,
    tier: $("tier").value || null,
    exclude: [...state.skipped].slice(-MAX_EXCLUDE),
  });
  await show(found);
  if (found === null) {
    const skipped = state.skipped.size;
    const nothing = `${before} Nothing else is waiting here.`.trim();
    if (skipped) {
      say(`${nothing} You skipped ${skipped}.`, "", {
        label: "Offer skipped items again",
        run: () => {
          state.skipped.clear();
          next();
        },
      });
    } else {
      say(nothing, before ? "good" : "");
    }
  }
  updateBacklog();
}

function next() {
  if (state.item || !reviewer()) return undefined;
  return exclusive(async () => {
    say("");
    await claimNext();
  });
}

function skip() {
  return exclusive(async () => {
    const { id } = state.item;
    try {
      await api(`v1/reviews/${id}/release`, { reviewer: reviewer() });
    } catch (error) {
      // Someone else has it, or it was settled: it has left this reviewer either way.
      if (error.status !== 409) throw error;
    }
    state.skipped.add(id);
    say("");
    await claimNext();
  });
}

function renew() {
  return exclusive(async () => {
    try {
      const item = await api(`v1/reviews/${state.item.id}/claim`, { reviewer: reviewer() });
      // Only the lease changes, so a half-written answer stays.
      state.item.claim_expires_at = item.claim_expires_at;
      tick();
    } catch (error) {
      await lost(error);
    }
  });
}

// A conflict means the item is no longer this reviewer's to answer.
async function lost(error) {
  if (error.status !== 409) throw error;
  await show(null);
  say(`This item is gone and your answer was not recorded: ${error.message}`, "bad");
  updateBacklog();
}

function submit(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const outcome =
    state.question.kind === "score" ? form.elements.score.valueAsNumber : pickedAnswer();
  if (outcome === undefined || Number.isNaN(outcome)) return undefined;
  const note = form.elements.note.value.trim() || null;
  return exclusive(async () => {
    const { item } = state;
    let result;
    try {
      result = await api(`v1/reviews/${item.id}/resolve`, { reviewer: reviewer(), outcome, note });
    } catch (error) {
      await lost(error);
      return;
    }
    const verdict = result.correct ? "which counts as right" : "which was wrong";
    // The resolved item carries the model's answer even when the claim withheld it.
    const recorded =
      `Recorded ${answerText(result.item.resolution)} for ${item.question}. ` +
      `The model said ${answerText(result.item.decision.answer)}, ${verdict}.`;
    say(recorded, "good");
    await show(null);
    if ($("keep-going").checked) await claimNext(recorded);
    else updateBacklog();
  });
}

// After a reload, go on with the item this reviewer still holds. The list shows it as
// anyone would see it, so renew the claim to get it as its holder sees it.
async function resume() {
  if (!reviewer()) return;
  const query = new URLSearchParams({ state: "claimed", claimed_by: reviewer(), limit: "1" });
  const { items } = await api(`v1/reviews?${query}`);
  if (!items.length) return;
  let item;
  try {
    item = await api(`v1/reviews/${items[0].id}/claim`, { reviewer: reviewer() });
  } catch (error) {
    if (error.status !== 409) throw error;
    return; // the lease ran out and someone else took it meanwhile
  }
  await show(item);
}

function onKey(event) {
  if (event.ctrlKey || event.metaKey || event.altKey || event.repeat) return;
  const typing = event.target.closest("textarea, select, input:not([type=radio], [type=checkbox])");
  if (typing) return;
  if (event.key === "n") next();
  else if (event.key === "s" && state.item) skip();
  else if (/^[1-9]$/.test(event.key)) pick(Number(event.key) - 1);
  else return;
  event.preventDefault();
}

// Who the API will record: the proxy's signed-in person, or a name typed here.
async function identify() {
  let identity;
  try {
    identity = await api("v1/reviews/identity");
  } catch (error) {
    if (!(error instanceof ApiError) || error.status !== 401) {
      // Unknown yet: offer the name field. Behind a proxy the API checks a typed name
      // against the signed-in one anyway.
      $("reviewer").value = remember.get("reviewer") ?? "";
      throw error;
    }
    state.signedOut = true;
    $("reviewer").value = "";
    $("reviewer").disabled = true;
    say(`You aren't signed in, so nothing can be claimed: ${error.message}`, "bad");
    return;
  }
  if (identity.mode === "proxy") {
    state.signedIn = identity.reviewer;
    $("reviewer").value = identity.reviewer;
    $("reviewer").disabled = true;
    $("signed-in").hidden = false;
  } else {
    $("reviewer").value = remember.get("reviewer") ?? "";
    if (!reviewer()) say("Enter your name at the top to claim an item.");
  }
}

async function start() {
  $("keep-going").checked = remember.get("keep-going") !== "no";
  $("reviewer").disabled = true; // until it's known whether the name is typed here
  $("reviewer").addEventListener("input", updateControls);
  $("reviewer").addEventListener("change", () => {
    remember.set("reviewer", reviewer());
    if (reviewer()) say("");
    exclusive(resume);
  });
  $("keep-going").addEventListener("change", (event) =>
    remember.set("keep-going", event.target.checked ? "yes" : "no"),
  );
  $("next").addEventListener("click", next);
  document.addEventListener("keydown", onKey);
  setInterval(tick, 1000);
  setInterval(() => {
    if (!document.hidden) refreshBacklog().catch(() => {}); // the next poll tries again
  }, BACKLOG_POLL_MS);
  await exclusive(async () => {
    await identify();
    const { questions } = await api("v1/questions");
    for (const question of questions) addQuestion(question.id);
    await refreshBacklog();
    await resume();
  });
  if (!nameLocked()) $("reviewer").disabled = false;
}

start();
