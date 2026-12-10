"use strict";

window.VocalJournal = (() => {
  const byId = id => document.getElementById(id);
  const labels = ["happy", "neutral", "sad", "angry", "fearful", "disgusted", "surprised"];
  const display = label => label[0].toUpperCase() + label.slice(1);
  const percentage = value => value.toFixed(2) + "%";
  const gain = value => (value >= 0 ? "+" : "") + value.toFixed(2) + " pp";
  const dateTime = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });
  const dayDisplay = new Intl.DateTimeFormat(undefined, { month: "short", day: "numeric" });
  const dateKey = date => [date.getFullYear(), date.getMonth(), date.getDate()].join("-");
  let user = null;
  let ready = false;
  let registering = false;
  let recordings = [];
  let benchmark = null;
  let benchmarkPending = false;
  let historyVersion = 0;

  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  async function request(path, options) {
    const response = await fetch("/api/" + path, { cache: "no-store", ...options });
    const data = await response.json();
    if (!response.ok) {
      const error = new Error(data.error || "Request failed. Try again.");
      error.status = response.status;
      throw error;
    }
    return data;
  }

  function jsonOptions(method, payload) {
    return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) };
  }

  function view() {
    return ["check-in", "journal", "benchmarks"].find(name => location.hash === "#" + name) || "check-in";
  }

  function showView() {
    const active = view();
    byId("auth").hidden = !ready || !!user || active !== "journal";
    byId("checkInView").hidden = !ready || active !== "check-in";
    byId("journalView").hidden = !user || active !== "journal";
    byId("benchmarkView").hidden = active !== "benchmarks";
    for (const link of document.querySelectorAll("[data-view]")) {
      if (link.dataset.view === active) link.setAttribute("aria-current", "page");
      else link.removeAttribute("aria-current");
    }
    if (user && active === "journal") refreshHistory();
    if (active === "benchmarks") loadBenchmark();
  }

  function setUser(next, clearRecording = true) {
    user = next;
    ready = true;
    historyVersion++;
    recordings = [];
    byId("entries").replaceChildren();
    byId("trendChart").replaceChildren();
    byId("trendDetail").replaceChildren();
    byId("accountName").hidden = !next;
    byId("accountName").textContent = next?.username || "";
    byId("signOut").hidden = !next;
    byId("keepAudioOption").hidden = !next;
    byId("checkInIntro").textContent = next
      ? "Record up to five seconds and add the result to your journal."
      : "Record up to five seconds to explore how the model reads your vocal expression.";
    if (clearRecording) document.dispatchEvent(new Event("journal-session-changed"));
    showView();
  }

  function choose(register) {
    registering = register;
    byId("chooseLogin").setAttribute("aria-pressed", String(!register));
    byId("chooseRegister").setAttribute("aria-pressed", String(register));
    byId("authTitle").textContent = register ? "Create your local account" : "Sign in to your journal";
    byId("authSubmit").textContent = register ? "Create account" : "Sign in";
    byId("password").autocomplete = register ? "new-password" : "current-password";
    byId("authStatus").textContent = "";
  }

  async function refreshHistory() {
    const version = ++historyVersion;
    const status = byId("historyStatus");
    status.hidden = false;
    status.textContent = "Loading your check-ins…";
    try {
      const result = await request("recordings");
      if (version !== historyVersion) return;
      recordings = result.recordings;
      renderHistory();
      renderTrends();
      status.hidden = true;
    } catch (error) {
      if (version !== historyVersion) return;
      if (error.status === 401) setUser(null);
      else status.textContent = error.message;
    }
  }

  function renderHistory() {
    byId("entryCount").textContent = recordings.length + (recordings.length === 1 ? " check-in" : " check-ins");
    if (!recordings.length) {
      const link = element("a", "Record your first check-in", "text-link");
      link.href = "#check-in";
      byId("entries").replaceChildren(element("p", "Your timeline will appear here after you record a voice check-in.", "empty"), link);
      return;
    }
    byId("entries").replaceChildren(...recordings.map(recordingCard));
  }

  function recordingCard(entry) {
    const panel = element("details", undefined, "entry");
    const summary = element("summary", undefined, "entry-summary");
    const label = element("span", display(entry.emotion), "emotion");
    label.dataset.emotion = entry.emotion;
    const timestamp = element("time", dateTime.format(new Date(entry.created_at)));
    timestamp.dateTime = entry.created_at;
    const details = element("span", undefined, "entry-meta");
    details.append(timestamp, element("span", entry.duration.toFixed(1) + " s"));
    summary.append(label, details, element("span", "Details", "entry-open"));
    panel.append(summary);

    const breakdown = element("p", undefined, "score-list");
    breakdown.append(...[...labels].sort((a, b) => entry.scores[b] - entry.scores[a]).map(key =>
      element("span", display(key) + " " + (entry.scores[key] * 100).toFixed(1) + "%")));
    panel.append(breakdown);
    if (entry.has_audio) {
      const audio = element("audio");
      audio.controls = true;
      audio.preload = "none";
      audio.setAttribute("aria-label", "Play recording from " + timestamp.textContent);
      audio.src = "/api/recordings/" + entry.id + "/audio";
      panel.append(audio);
    }
    const form = element("form", undefined, "note-form");
    const noteLabel = element("label", "Your note");
    const note = element("textarea");
    note.maxLength = 500;
    note.rows = 2;
    note.value = entry.note;
    note.placeholder = "What was happening when you recorded this?";
    noteLabel.append(note);
    const save = element("button", "Save note", "secondary");
    const remove = element("button", "Delete check-in", "quiet danger");
    remove.type = "button";
    const status = element("p", "", "form-status");
    status.setAttribute("role", "status");
    const buttons = element("div", undefined, "note-actions");
    buttons.append(save, remove);
    form.append(noteLabel, buttons, status);
    form.addEventListener("submit", async event => {
      event.preventDefault();
      save.disabled = true;
      try {
        await request("recordings/" + entry.id, jsonOptions("PATCH", { note: note.value }));
        status.textContent = "Note saved.";
      } catch (error) {
        status.textContent = error.message;
      } finally {
        save.disabled = false;
      }
    });
    remove.addEventListener("click", async () => {
      if (!window.confirm("Delete this check-in and any saved audio?")) return;
      remove.disabled = true;
      try {
        await request("recordings/" + entry.id, { method: "DELETE" });
        await refreshHistory();
      } catch (error) {
        status.textContent = error.message;
        remove.disabled = false;
      }
    });
    panel.append(form);
    return panel;
  }

  function renderTrends() {
    const range = Number(byId("trendRange").value);
    const days = new Map();
    const today = new Date();
    for (let i = range - 1; i >= 0; i--) {
      const date = new Date(today.getFullYear(), today.getMonth(), today.getDate() - i);
      days.set(dateKey(date), { date, count: 0, emotions: {} });
    }
    for (const entry of recordings) {
      const day = days.get(dateKey(new Date(entry.created_at)));
      if (day) {
        day.count++;
        day.emotions[entry.emotion] = (day.emotions[entry.emotion] || 0) + 1;
      }
    }
    const points = [...days.values()];
    const maximum = Math.max(...points.map(day => day.count));
    byId("trendChart").classList.toggle("dense", range === 30);
    byId("trendChart").style.setProperty("--days", range);
    byId("trendDetail").textContent = maximum ? "Select a day for its emotion counts." : "No check-ins in this time range.";
    byId("trendChart").replaceChildren(...points.map((day, index) => {
      const caption = dayDisplay.format(day.date);
      const column = element("button", undefined, "trend-day");
      column.type = "button";
      const breakdown = labels.filter(label => day.emotions[label])
        .map(label => display(label) + " " + day.emotions[label]).join(", ");
      const description = caption + " · " + (breakdown || "No check-ins");
      column.setAttribute("aria-label", description);
      column.setAttribute("aria-pressed", "false");
      column.title = description;
      const track = element("span", undefined, "trend-track");
      const bar = element("span", undefined, "trend-bar");
      bar.style.height = (maximum ? day.count / maximum * 100 : 0) + "%";
      for (const label of labels.filter(key => day.emotions[key])) {
        const segment = element("span");
        segment.dataset.emotion = label;
        segment.style.flexGrow = day.emotions[label];
        bar.append(segment);
      }
      track.append(bar);
      const tick = range === 7 || index % 7 === 0 || index === range - 1 ? day.date.getDate() : "";
      column.append(track, element("span", tick, "tick"));
      column.addEventListener("click", () => {
        byId("trendChart").querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
        column.setAttribute("aria-pressed", "true");
        byId("trendDetail").textContent = description;
      });
      return column;
    }));
    byId("trendLegend").replaceChildren(...labels.map(label => {
      const node = element("span", display(label), "legend-item");
      node.dataset.emotion = label;
      return node;
    }));
  }

  async function loadBenchmark() {
    if (benchmark || benchmarkPending) return;
    benchmarkPending = true;
    const status = byId("benchmarkStatus");
    status.hidden = false;
    status.textContent = "Loading the saved benchmark results…";
    try {
      benchmark = await request("benchmark");
      byId("testCount").textContent = benchmark.test_count.toLocaleString();
      renderBenchmark();
      renderClassTable();
      byId("benchmarkContent").hidden = false;
      status.hidden = true;
    } catch (error) {
      benchmark = null;
      status.textContent = error.message;
    } finally {
      benchmarkPending = false;
    }
  }

  function renderBenchmark() {
    const select = byId("metricSelect");
    const metric = select.value;
    const metricName = select.selectedOptions[0].textContent;
    const [fineTuned, ...baselines] = benchmark.models;
    const wins = [[percentage(fineTuned.metrics[metric]), metricName + " · Fine-tuned Wav2Vec 2.0"]].concat(
      baselines.map(model => [gain(fineTuned.metrics[metric] - model.metrics[metric]), metricName + " vs. " + model.name]));
    byId("gains").replaceChildren(...wins.map(([value, caption], index) => {
      const tile = element("div", undefined, index === 0 ? "gain lead" : "gain");
      tile.append(element("strong", value), element("span", caption));
      return tile;
    }));
    byId("modelBars").replaceChildren(...benchmark.models.map((model, index) => {
      const row = element("div", undefined, "benchmark-bar");
      const head = element("div", undefined, "cardhead");
      head.append(element("span", model.name), element("strong", percentage(model.metrics[metric])));
      const track = element("div", undefined, "track");
      const fill = element("span", undefined, index === 0 ? "fill primary-fill" : "fill");
      fill.style.width = model.metrics[metric] + "%";
      track.append(fill);
      row.append(head, track);
      return row;
    }));
  }

  function renderClassTable() {
    const [fineTuned, svm, clap] = benchmark.models;
    const table = byId("classTable");
    const header = table.createTHead().insertRow();
    for (const label of ["Emotion", "Test clips", "Wav2Vec 2.0", "MFCC + SVM", "CLAP", "Gain vs. SVM", "Gain vs. CLAP"]) {
      const cell = element("th", label);
      cell.scope = "col";
      header.append(cell);
    }
    const body = table.createTBody();
    for (const label of [...labels].sort()) {
      const row = body.insertRow();
      const name = element("th", display(label));
      name.scope = "row";
      row.append(name);
      const values = [fineTuned, svm, clap].map(model => model.per_class_f1[label]);
      const [best, classical, zeroShot] = values;
      const items = [benchmark.support[label], ...values.map(percentage), gain(best - classical), gain(best - zeroShot)];
      for (const value of items) row.append(element("td", value));
    }
  }

  byId("chooseLogin").addEventListener("click", () => choose(false));
  byId("chooseRegister").addEventListener("click", () => choose(true));
  byId("authForm").addEventListener("submit", async event => {
    event.preventDefault();
    const submit = byId("authSubmit");
    const status = byId("authStatus");
    submit.disabled = true;
    status.textContent = registering ? "Creating account…" : "Signing in…";
    try {
      const payload = Object.fromEntries(new FormData(event.target));
      const result = await request(registering ? "register" : "login", jsonOptions("POST", payload));
      event.target.reset();
      status.textContent = "";
      choose(false);
      setUser(result.user);
    } catch (error) {
      status.textContent = error.message;
    } finally {
      submit.disabled = false;
    }
  });
  byId("signOut").addEventListener("click", async event => {
    event.currentTarget.disabled = true;
    try {
      await request("logout", { method: "POST" });
      setUser(null);
      location.hash = "#check-in";
    } catch (error) {
      byId("appStatus").textContent = error.message;
    } finally {
      byId("signOut").disabled = false;
    }
  });
  byId("trendRange").addEventListener("change", renderTrends);
  byId("metricSelect").addEventListener("change", renderBenchmark);
  window.addEventListener("hashchange", showView);
  request("session").then(result => {
    byId("storageNotice").textContent = result.hosted
      ? "Your account and journal are stored on the Vocal Journal server. Use a unique password."
      : "Your account and journal are stored on this computer.";
    setUser(result.user);
  }).catch(() => {
    setUser(null);
    byId("appStatus").textContent = "The local service is unavailable. Restart Vocal Journal and reload this page.";
  });
  showView();

  return {
    request,
    signedIn: () => !!user,
    sessionExpired: () => setUser(null, false),
    entrySaved: () => { if (view() === "journal") refreshHistory(); },
  };
})();
