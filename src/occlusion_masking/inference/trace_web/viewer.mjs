import {Timeline, isUsedStep, projectEpisode} from "./timeline.mjs";

const $ = id => document.getElementById(id);
const PAGE_SIZE = 6;
const STATUS = {
  executed: "Executed", blended: "Blended", pending: "Pending", discarded: "Discarded",
  sent: "Dispatched only", unknown: "Unknown",
};
const CHUNK_COLORS = [
  {fill: "#d9ebf5", edge: "#236b97"},
  {fill: "#eae0f5", edge: "#7750a3"},
  {fill: "#f8e8cc", edge: "#986219"},
  {fill: "#daeee7", edge: "#2e7969"},
];
const UNACTIVATED_COLOR = {fill: "#f1f3f2", edge: "#687b75"};
const state = {
  timeline: new Timeline(), offset: 0, traceStatus: null, malformed: 0, trailing: 0,
  episodeId: null, selected: null, page: 0, cursor: null, follow: false, view: null,
};
let animation = null;

function node(tag, text, className) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (className) item.className = className;
  return item;
}

function ms(event) { return event.t_ns / 1e6; }
function elapsedText(value) { return Number.isFinite(value) ? value.toFixed(2) + " ms" : "—"; }
function valueText(value) { return Number.isFinite(value) ? value.toFixed(5) : "Unknown"; }
function channelIndex() { return Number($("channel").value || 0); }
function timeLabel(value) { return (value / 1000).toFixed(3) + " s"; }
function currentEpisode() { return state.timeline.episodes.get(state.episodeId); }
function chunkTime(chunk) { return ms(chunk.activated ?? chunk.received); }
function chunkColor(index) { return index >= 0 ? CHUNK_COLORS[index % CHUNK_COLORS.length] : UNACTIVATED_COLOR; }

async function getJSON(url) {
  const response = await fetch(url, {cache: "no-store"});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "Could not read the trace");
  return data;
}

function updateConnection(message) {
  const loss = Math.max(state.timeline.gaps, state.traceStatus?.events_dropped ?? 0);
  $("loss-metric").textContent = String(loss);
  const indicator = $("connection");
  if (message) {
    indicator.textContent = "Read error";
    indicator.className = "indicator warning";
  } else if (state.traceStatus) {
    indicator.textContent = state.traceStatus.complete && !state.malformed && !state.trailing
      ? "Recording complete" : "Recording incomplete";
    indicator.className = loss || !state.traceStatus.complete ? "indicator warning" : "indicator";
  } else {
    indicator.textContent = "Live recording";
    indicator.className = "indicator live";
  }
  const notices = [];
  if (message) notices.push(message);
  if (loss) notices.push(String(loss) + " trace event(s) were lost");
  if (state.malformed) notices.push(String(state.malformed) + " line(s) could not be read");
  if (state.trailing) notices.push("The final event line is incomplete");
  if (state.traceStatus?.writer_error) notices.push(state.traceStatus.writer_error);
  $("notice").textContent = notices.join(" · ");
  $("notice").hidden = !notices.length;
}

function refresh() {
  const episodes = [...state.timeline.episodes.keys()];
  if ($("episode").options.length !== episodes.length) {
    $("episode").replaceChildren(...episodes.map(id => node("option", id)));
  }
  if (!state.episodeId && episodes.length) state.episodeId = episodes[0];
  if (!currentEpisode()) {
    $("chunks").textContent = "Waiting for action chunks…";
    return;
  }
  $("episode").value = state.episodeId;
  const episode = currentEpisode();
  state.view = projectEpisode(episode, Boolean(state.traceStatus));
  const local = state.view.localP95Ms;
  const remote = state.view.remoteP95Ms;
  $("query-metric-label").textContent = local === null && remote !== null ? "Client round trip P95" : "Inference P95";
  $("inference-metric").textContent = elapsedText(local ?? remote);
  $("end-to-end-metric").textContent = elapsedText(state.view.endToEndP95Ms);
  $("commands-metric").textContent = String(state.view.confirmedCommands) + " / " + state.view.commands.length;
  const asynchronous = state.manifest.inference_mode === "async";
  const background = asynchronous || state.view.requests.some(request => request.background);
  const complete = state.view.requests.filter(request => request.durationMs !== null && (!background || request.background));
  const overlapping = complete.filter(request => request.commandsDuring > 0).length;
  $("background-legend").hidden = !background;
  $("overlap-label").textContent = background ? "Background requests with commands" : "Requests with commands";
  $("overlap-metric").textContent = complete.length ? overlapping + " / " + complete.length : "—";
  const {commandGapP95Ms, commandGapMaxMs, missedTicks, bufferUnderruns, controlFaults} = state.view;
  $("command-gap-metric").textContent = commandGapP95Ms === null ? "—"
    : commandGapP95Ms.toFixed(2) + " / " + elapsedText(commandGapMaxMs);
  $("missed-ticks-card").hidden = !asynchronous && missedTicks === 0;
  $("underrun-card").hidden = !asynchronous && bufferUnderruns === 0;
  $("missed-ticks-metric").textContent = String(missedTicks);
  $("underrun-metric").textContent = String(bufferUnderruns);
  $("control-fault-legend").hidden = controlFaults.length === 0;
  if (state.follow || state.cursor === null) {
    const initial = state.follow ? episode.last / 1e6 : state.view.chunks.length
      ? chunkTime(state.view.chunks[0]) : episode.first / 1e6;
    selectTime(initial);
  } else {
    render();
  }
}

function selectTime(value, updateChunk = true) {
  const episode = currentEpisode();
  if (!episode) return;
  state.cursor = Math.max(episode.first / 1e6, Math.min(episode.last / 1e6, value));
  if (updateChunk && state.view.chunks.length) {
    const active = state.view.activeChunks.findLast(chunk => chunk.startNs / 1e6 <= state.cursor);
    let selected = state.view.chunks.findIndex(chunk => chunk.id === active?.id);
    if (selected < 0) {
      selected = Math.max(0, state.view.chunks.findLastIndex(chunk => chunkTime(chunk) <= state.cursor));
    }
    const chunk = state.view.chunks[selected];
    let command = null;
    for (const candidate of state.view.commands) {
      const time = ms(candidate.consumed ?? candidate.dispatched);
      if (time <= state.cursor && (!command || time >= ms(command.consumed ?? command.dispatched))) {
        command = candidate;
      }
    }
    const indexedStep = command?.dispatched.data.sources?.find(source => source.chunk_id === chunk.id)?.step_index;
    state.selected = {id: chunk.id, step: indexedStep ?? null};
    state.page = Math.floor(selected / PAGE_SIZE);
  }
  render();
}

function drawSetup(id) {
  const canvas = $(id);
  const rect = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(rect.width * ratio);
  canvas.height = Math.round(rect.height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  ctx.font = "11px system-ui, sans-serif";
  return {ctx, width: rect.width, height: rect.height, left: Math.min(124, rect.width * .30), right: rect.width - 24};
}

function domain() {
  const episode = currentEpisode();
  const first = episode.first / 1e6;
  const last = Math.max(first + 1, episode.last / 1e6);
  const span = Math.min(last - first, Number($("window").value) || last - first);
  const start = Math.max(first, Math.min(last - span, state.cursor - span * .42));
  return [start, start + span];
}

function timeAxis(frame, start, end, top, bottom) {
  const {ctx, left, right} = frame;
  ctx.textAlign = "center";
  const count = frame.width < 550 ? 4 : 7;
  for (let i = 0; i <= count; i++) {
    const value = start + (end - start) * (i / count);
    const x = left + (right - left) * (i / count);
    ctx.fillStyle = "#536865";
    ctx.fillText(timeLabel(value), x, bottom + 14, 75);
    ctx.strokeStyle = "#e5ece9";
    ctx.beginPath();
    ctx.moveTo(x, top);
    ctx.lineTo(x, bottom);
    ctx.stroke();
  }
  ctx.textAlign = "left";
  return value => left + (right - left) * ((value - start) / (end - start));
}

function drawCursor(ctx, x, top, bottom, left, right) {
  if (x < left || x > right) return;
  ctx.strokeStyle = "#314743";
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(x, top);
  ctx.lineTo(x, bottom);
  ctx.stroke();
  ctx.setLineDash([]);
}

function drawActiveChunks(frame, toX, y) {
  const {ctx, left, right} = frame;
  state.view.activeChunks.forEach((chunk, index) => {
    const start = toX(chunk.startNs / 1e6);
    const end = toX(chunk.endNs / 1e6);
    if (end < left || start > right) return;
    const x = Math.max(left, start);
    const width = Math.max(1, Math.min(right, end) - x);
    const color = chunkColor(index);
    ctx.fillStyle = color.fill;
    ctx.fillRect(x, y - 10, width, 20);
    ctx.fillStyle = color.edge;
    ctx.fillRect(x, y - 10, width, 2);
    if (start >= left) ctx.fillRect(start, y - 10, 2, 20);
    if (index + 1 === state.view.activeChunks.length && end <= right) {
      ctx.fillRect(Math.max(x, end - 2), y - 10, 2, 20);
    }
    if (width >= 46) ctx.fillText(chunk.id, x + 6, y + 4, width - 12);
  });
}

function drawReadyChunks(frame, toX, y) {
  const {ctx, left, right} = frame;
  for (const chunk of state.view.chunks) {
    const receipt = toX(ms(chunk.received));
    const end = toX(chunk.readyUntilNs / 1e6);
    if (end < left || receipt > right) continue;
    const start = Math.max(left, receipt);
    const width = Math.max(1, Math.min(end, right) - start);
    ctx.fillStyle = "#f7ebd2";
    ctx.fillRect(start, y - 7, width, 14);
    ctx.fillStyle = "#c6963d";
    if (receipt >= left) ctx.fillRect(receipt, y - 7, 2, 14);
    if (width >= 47) {
      ctx.fillStyle = "#79591f";
      ctx.fillText(chunk.id, start + 6, y + 4, width - 12);
    }
  }
}

function drawTimeline() {
  const frame = drawSetup("timing");
  const {ctx, left, right} = frame;
  const [start, end] = domain();
  const bottom = frame.height - 20;
  const toX = timeAxis(frame, start, end, 4, bottom);
  const lanes = ["Observations", "Inference", "Ready chunks", "Active chunks", "Commands", "Feedback"];
  const laneY = index => 20 + index * ((bottom - 28) / (lanes.length - 1));
  lanes.forEach((label, index) => {
    const y = laneY(index);
    ctx.fillStyle = "#536865";
    ctx.fillText(label, 3, y + 4, left - 9);
    ctx.fillStyle = "#eff4f1";
    ctx.fillRect(left, y, right - left, 1);
  });
  const marks = (events, lane, color, width) => {
    ctx.fillStyle = color;
    for (const event of events) {
      const x = toX(ms(event));
      if (x >= left && x <= right) ctx.fillRect(x - width / 2, laneY(lane) - 5, width, 11);
    }
  };
  marks(state.view.observations, 0, "#558aaf", 3);
  for (const request of state.view.requests) {
    const first = ms(request.start ?? request.finish);
    const last = request.finish ? ms(request.finish) : end;
    const lo = Math.max(left, toX(first));
    const hi = Math.min(right, toX(last));
    if (hi < lo) continue;
    ctx.fillStyle = request.finish?.data.status === "error" ? "#b3693b" : request.background ? "#7253bd" : "#546b79";
    ctx.fillRect(lo, laneY(1) - 8, Math.max(2, hi - lo), 16);
    if (request.commandsDuring !== null && hi - lo >= 39) {
      ctx.fillStyle = "#fff";
      ctx.fillText(request.commandsDuring + " cmd", lo + 4, laneY(1) + 4, hi - lo - 8);
    }
  }
  drawReadyChunks(frame, toX, laneY(2));
  drawActiveChunks(frame, toX, laneY(3));
  marks(state.view.commands.map(command => command.dispatched), 4, "#6ab2d8", 2);
  marks(state.view.commands.filter(command => command.consumed).map(command => command.consumed), 4, "#16806a", 2);
  marks(state.view.controlFaults, 4, "#b04432", 5);
  marks(state.view.feedback, 5, "#af572f", 2);
  drawCursor(ctx, toX(state.cursor), 4, bottom, left, right);
}

function drawSignals() {
  const frame = drawSetup("signals");
  const {ctx, left, right} = frame;
  const bottom = frame.height - 22;
  const [start, end] = domain();
  const x = timeAxis(frame, start, end, 6, bottom);
  const dim = channelIndex();
  const channel = state.manifest.channels?.[dim];
  const sharedUnits = !channel || channel.action_unit?.replace(/_absolute$/, "") === channel.state_unit;
  $("signal-group-control").hidden = sharedUnits;
  if (!sharedUnits) {
    $("signal-group").options[0].textContent = "Commands (" + channel.action_unit + ")";
    $("signal-group").options[1].textContent = "Feedback (" + channel.state_unit + ")";
  }
  const showCommands = sharedUnits || $("signal-group").value === "action";
  const showFeedback = sharedUnits || $("signal-group").value === "feedback";
  $("legend-prediction").hidden = !showCommands;
  $("legend-command").hidden = !showCommands;
  $("legend-feedback").hidden = !showFeedback;
  const inWindow = point => point[0] >= start && point[0] <= end && Number.isFinite(point[1]);
  const series = [
    {visible: showCommands, color: "#7857ba",
     points: state.view.commands.map(row => [ms(row.dispatched), row.dispatched.data.prediction?.[dim]])},
    {visible: showCommands, color: "#04785e",
     points: state.view.commands.map(row => [ms(row.dispatched), row.dispatched.data.values?.[dim]])},
    {visible: showFeedback, color: "#af4b23",
     points: state.view.feedback.map(event => [ms(event), event.data.values?.[dim]])},
  ].filter(line => line.visible)
    .map(line => ({...line, points: line.points.filter(inWindow).sort((a, b) => a[0] - b[0])}));
  let lo = Infinity;
  let hi = -Infinity;
  for (const line of series) {
    for (const [, value] of line.points) {
      lo = Math.min(lo, value);
      hi = Math.max(hi, value);
    }
  }
  if (!Number.isFinite(lo)) {
    ctx.fillStyle = "#536865";
    ctx.fillText("No samples in this time window", left + 8, 28);
    return;
  }
  const pad = Math.max((hi - lo) * .08, .0005);
  lo -= pad;
  hi += pad;
  const y = value => bottom - ((value - lo) / (hi - lo)) * (bottom - 9);
  for (let i = 0; i <= 4; i++) {
    const value = lo + (hi - lo) * (i / 4);
    ctx.fillStyle = "#536865";
    ctx.fillText(value.toPrecision(4), 4, y(value) + 3, left - 8);
    ctx.fillStyle = "#eff4f1";
    ctx.fillRect(left, y(value), right - left, 1);
  }
  for (const line of series) {
    ctx.strokeStyle = line.color;
    ctx.fillStyle = line.color;
    ctx.lineWidth = 1.55;
    ctx.beginPath();
    line.points.forEach(([t, value], i) => i ? ctx.lineTo(x(t), y(value)) : ctx.moveTo(x(t), y(value)));
    ctx.stroke();
    if (line.points.length === 1) {
      const [[t, value]] = line.points;
      ctx.fillRect(x(t) - 2, y(value) - 2, 4, 4);
    }
  }
  drawCursor(ctx, x(state.cursor), 6, bottom, left, right);
}

function setChunk(chunk, step = null) {
  stopPlayback();
  state.follow = false;
  state.selected = {id: chunk.id, step: step?.index ?? null};
  const command = step?.contributions[0]?.command;
  selectTime(command ? ms(command.consumed ?? command.dispatched) : chunkTime(chunk), false);
}

function renderChunks() {
  const {chunks, activeChunks} = state.view;
  const first = state.page * PAGE_SIZE;
  const visible = chunks.slice(first, first + PAGE_SIZE);
  $("older").disabled = state.page < 1;
  $("newer").disabled = first + PAGE_SIZE >= chunks.length;
  $("page").textContent = chunks.length ? (first + 1) + "–" + (first + visible.length) + " of " + chunks.length : "—";
  const list = $("chunks");
  const key = [state.episodeId, state.page, state.selected?.id, state.selected?.step, state.timeline.lastSeq,
    Boolean(state.traceStatus)].join("/");
  if (list.dataset.renderKey === key) return;
  list.dataset.renderKey = key;
  list.replaceChildren();
  if (!visible.length) {
    list.textContent = "No action chunks recorded";
    return;
  }
  for (const chunk of visible) {
    const row = node("div", undefined, "chunk-row");
    const color = chunkColor(activeChunks.findIndex(item => item.id === chunk.id));
    row.style.setProperty("--chunk-edge", color.edge);
    row.style.setProperty("--chunk-fill", color.fill);
    const used = chunk.steps.filter(isUsedStep).length;
    const label = node("button", chunk.id, "chunk-label");
    label.append(node("small", used + "/" + chunk.steps.length + " used · " + timeLabel(chunkTime(chunk))));
    label.addEventListener("click", () => setChunk(chunk));
    const items = node("div", undefined, "chunk-items");
    items.style.gridTemplateColumns = "repeat(" + chunk.steps.length + ", minmax(8px, 1fr))";
    for (const step of chunk.steps) {
      const item = node("button", undefined, step.status);
      if (step.index > 0 && isUsedStep(step) !== isUsedStep(chunk.steps[step.index - 1])) {
        item.classList.add("execution-boundary");
      }
      const name = chunk.id + " · step " + step.index + " · " + STATUS[step.status];
      item.title = step.reason ? name + " (" + step.reason.replaceAll("_", " ") + ")" : name;
      item.setAttribute("aria-label", item.title);
      item.setAttribute("aria-pressed", String(state.selected?.id === chunk.id && state.selected.step === step.index));
      item.addEventListener("click", () => setChunk(chunk, step));
      items.append(item);
    }
    row.append(label, items);
    list.append(row);
  }
}

function showDetails() {
  const detail = $("detail");
  const chunk = state.view.chunks.find(item => item.id === state.selected?.id);
  const step = chunk?.steps[state.selected?.step];
  $("detail-title").textContent = step ? chunk.id + " · step " + step.index : "Chunk details";
  if (!chunk) {
    detail.replaceChildren(node("p", "Select an action chunk or step."));
    return;
  }
  const fields = node("dl");
  const row = (name, value) => fields.append(node("dt", name), node("dd", value));
  const request = state.view.requests.find(record => record.id === chunk.received.data.request_id);
  const activation = chunk.activated?.data;
  row("Chunk", chunk.id);
  row("Request", request?.id ?? "Unknown");
  if (request?.background === true) row("Scheduling", "Background prefetch");
  if (request?.background === false) row("Scheduling", "Foreground inference");
  if (request?.start) row("Request started", timeLabel(ms(request.start)));
  row("Chunk ready", timeLabel(ms(chunk.received)));
  row(request?.mode === "remote" ? "Client round trip" : "Inference duration", elapsedText(request?.durationMs));
  if (request?.mode === "remote") row("Server inference", elapsedText(request.serverMs));
  if (request?.commandsDuring != null) row("Commands during inference", String(request.commandsDuring));
  if (request?.background) {
    row("Observation to ready", elapsedText(chunk.captureToReadyMs));
    row("Ready to active", elapsedText(chunk.readyToActiveMs));
  }
  row("Action wait", elapsedText(chunk.waitMs));
  row("Observation to execution", elapsedText(chunk.endToEndMs));
  if (chunk.handoffGapMs !== null) row("Handoff command gap", elapsedText(chunk.handoffGapMs));
  if (Number.isInteger(chunk.observationStep) && Number.isInteger(activation?.control_step)) {
    row("Observation → activation", chunk.observationStep + " → " + activation.control_step);
  }
  if (Number.isInteger(activation?.first_prediction_index)) {
    row("First prediction index", String(activation.first_prediction_index));
  }
  if (Number.isInteger(activation?.window_steps)) {
    row("Execution window", activation.window_steps + " of " + chunk.steps.length + " steps");
  }
  if (state.manifest.inference_mode === "async" && Number.isInteger(activation?.tail_limit_steps)) {
    row("Tail limit", activation.tail_limit_steps + " steps");
  }
  if (step) {
    const channel = state.manifest.channels?.[channelIndex()];
    row("Step state", STATUS[step.status]);
    if (step.reason) row("Reason", step.reason.replaceAll("_", " "));
    row("Raw prediction", valueText(step.values[channelIndex()]) + (channel ? " " + channel.action_unit : ""));
  }
  detail.replaceChildren(fields);
  if (!step) {
    detail.append(node("p", "Select a colored step to inspect its source, command and feedback."));
    return;
  }
  for (const use of step.contributions) {
    const command = use.command;
    const data = command.dispatched.data;
    detail.append(node("p", data.command_id + " · " + timeLabel(ms(command.consumed ?? command.dispatched))
      + " · " + (command.consumed ? "Consumed" : "Dispatch recorded")));
    const list = node("ul");
    if (Number.isInteger(data.control_step)) list.append(node("li", "Control step " + data.control_step));
    if (command.consumed && !use.blended && Number.isInteger(activation?.first_prediction_index)
        && Number.isInteger(activation?.window_steps)
        && step.index >= activation.first_prediction_index + activation.window_steps) {
      list.append(node("li", "Executed from the active chunk's valid tail"));
    }
    const simTime = command.consumed?.data.sim_time_s;
    if (Number.isFinite(simTime)) list.append(node("li", "Simulation time " + simTime.toFixed(3) + " s"));
    for (const source of data.sources ?? []) {
      list.append(node("li", source.chunk_id + " / step " + source.step_index + " · weight " + source.weight.toFixed(4)));
    }
    const channel = state.manifest.channels?.[channelIndex()];
    const measured = command.feedback?.data.values?.[channelIndex()];
    list.append(node("li", "Dispatched " + valueText(data.values?.[channelIndex()])
      + (channel ? " " + channel.action_unit : "")), node("li", "Measured " + valueText(measured)
      + (channel && Number.isFinite(measured) ? " " + channel.state_unit : "")));
    detail.append(list);
  }
}

function render() {
  const episode = currentEpisode();
  if (!episode || !state.view || state.cursor === null) return;
  $("cursor").min = String(episode.first / 1e6);
  $("cursor").max = String(Math.max(episode.first + 1000, episode.last) / 1e6);
  $("cursor").step = "0.001";
  $("cursor").value = String(state.cursor);
  $("cursor-time").value = timeLabel(state.cursor);
  $("follow").setAttribute("aria-pressed", String(state.follow));
  $("follow").textContent = state.traceStatus ? "Jump to latest" : state.follow ? "Following latest" : "Follow latest";
  drawTimeline();
  drawSignals();
  renderChunks();
  showDetails();
}

function stopPlayback() {
  if (animation !== null) window.clearInterval(animation);
  animation = null;
  $("play").textContent = "Play";
}

$("play").addEventListener("click", () => {
  if (!currentEpisode()) return;
  if (animation !== null) {
    stopPlayback();
    return;
  }
  state.follow = false;
  const first = currentEpisode().first / 1e6;
  const end = currentEpisode().last / 1e6;
  if (state.cursor >= end - .01) selectTime(first);
  let last = performance.now();
  $("play").textContent = "Pause";
  animation = window.setInterval(() => {
    const now = performance.now();
    selectTime(state.cursor + now - last);
    last = now;
    if (state.cursor >= end - .01) stopPlayback();
  }, 80);
});

$("follow").addEventListener("click", () => {
  if (!currentEpisode()) return;
  stopPlayback();
  state.follow = !state.traceStatus && !state.follow;
  if (state.follow || state.traceStatus) selectTime(currentEpisode().last / 1e6);
  else render();
});
$("cursor").addEventListener("input", event => {
  stopPlayback();
  state.follow = false;
  selectTime(Number(event.target.value));
});
$("timing").addEventListener("click", event => {
  if (!currentEpisode()) return;
  const width = $("timing").getBoundingClientRect().width;
  const left = Math.min(124, width * .30);
  const fraction = (event.offsetX - left) / (width - 24 - left);
  const [start, end] = domain();
  const target = start + (end - start) * Math.max(0, Math.min(1, fraction));
  stopPlayback();
  state.follow = false;
  selectTime(target);
});
$("episode").addEventListener("change", event => {
  stopPlayback();
  state.episodeId = event.target.value;
  state.cursor = null;
  state.selected = null;
  state.page = 0;
  refresh();
});
$("older").addEventListener("click", () => {
  if (state.page < 1) return;
  state.page--;
  state.follow = false;
  render();
});
$("newer").addEventListener("click", () => {
  if (!state.view || (state.page + 1) * PAGE_SIZE >= state.view.chunks.length) return;
  state.page++;
  state.follow = false;
  render();
});
$("window").addEventListener("change", render);
$("channel").addEventListener("change", render);
$("signal-group").addEventListener("change", render);
window.addEventListener("resize", render);

async function fetchEvents() {
  try {
    let page;
    do {
      page = await getJSON("/api/events?offset=" + state.offset);
      state.timeline.append(page.events);
      state.offset = page.offset;
      state.malformed += page.malformed;
      state.trailing = page.trailing_bytes;
      state.traceStatus = page.status;
    } while (page.more);
    if (!state.initialized) {
      state.follow = !state.traceStatus;
      state.initialized = true;
    }
    updateConnection();
    refresh();
    if (state.traceStatus && state.follow) {
      state.follow = false;
      render();
    }
  } catch (error) {
    updateConnection(error.message);
  }
  if (!state.traceStatus) window.setTimeout(fetchEvents, 300);
}

try {
  state.manifest = await getJSON("/api/run");
  const manifest = state.manifest;
  const context = [manifest.scenario_name ?? manifest.backend ?? "Trace", manifest.policy, manifest.evidence_kind];
  if (manifest.inference_mode === "async") context.push("Asynchronous prefetch");
  if (manifest.inference_mode === "sync") context.push("Synchronous inference");
  if (Number.isFinite(manifest.control_hz)) context.push("Target " + manifest.control_hz + " Hz");
  if (manifest.scenario?.seed != null) context.push("Seed " + manifest.scenario.seed);
  $("run-context").textContent = context.filter(Boolean).join(" · ");
  const options = (manifest.channels ?? []).map((channel, index) => {
    const option = node("option", channel.name + " (" + channel.state_unit + ")");
    option.value = String(index);
    return option;
  });
  $("channel").replaceChildren(...options);
  await fetchEvents();
} catch (error) {
  updateConnection(error.message);
}
