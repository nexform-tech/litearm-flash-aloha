function entry(map, id) {
  if (!map.has(id)) map.set(id, {});
  return map.get(id);
}

export class Timeline {
  constructor() {
    this.episodes = new Map();
    this.lastSeq = 0;
    this.gaps = 0;
  }

  append(events) {
    for (const event of events) {
      if (event.seq <= this.lastSeq) continue;
      this.gaps += event.seq - this.lastSeq - 1;
      this.lastSeq = event.seq;
      const data = event.data;
      if (typeof data.episode_id !== "string") continue;
      let episode = this.episodes.get(data.episode_id);
      if (!episode) {
        episode = {
          id: data.episode_id, observations: new Map(), requests: new Map(), chunks: new Map(),
          commands: new Map(), feedback: [], first: event.t_ns, last: event.t_ns,
        };
        this.episodes.set(episode.id, episode);
      }
      episode.first = Math.min(episode.first, event.t_ns);
      episode.last = Math.max(episode.last, event.t_ns);
      switch (event.type) {
        case "episode_started": episode.start = event; break;
        case "episode_ended": episode.end = event; break;
        case "observation": episode.observations.set(data.observation_id, event); break;
        case "inference_started": entry(episode.requests, data.request_id).start = event; break;
        case "inference_finished": entry(episode.requests, data.request_id).finish = event; break;
        case "chunk_received": entry(episode.chunks, data.chunk_id).received = event; break;
        case "chunk_activated": entry(episode.chunks, data.chunk_id).activated = event; break;
        case "chunk_discarded": {
          const chunk = entry(episode.chunks, data.chunk_id);
          (chunk.discards ??= []).push(event);
          break;
        }
        case "command_dispatched": entry(episode.commands, data.command_id).dispatched = event; break;
        case "command_consumed": entry(episode.commands, data.command_id).consumed = event; break;
        case "feedback":
          episode.feedback.push(event);
          if (data.command_id != null) entry(episode.commands, data.command_id).feedback = event;
          break;
      }
    }
  }
}

function elapsed(end, start) {
  if (!end || !start || end.t_ns < start.t_ns) return null;
  return (end.t_ns - start.t_ns) / 1e6;
}

export function isUsedStep(step) {
  return step.status === "executed" || step.status === "blended";
}

function activeChunkWindows(chunks, endNs) {
  const ordered = chunks.filter(chunk => chunk.activated && chunk.activated.t_ns <= endNs)
    .sort((a, b) => a.activated.t_ns - b.activated.t_ns || a.activated.seq - b.activated.seq);
  return ordered.map((chunk, index) => ({
    id: chunk.id, startNs: chunk.activated.t_ns,
    endNs: ordered[index + 1]?.activated.t_ns ?? endNs,
  }));
}

export function percentile(values, fraction) {
  if (!values.length) return null;
  const sorted = values.slice().sort((left, right) => left - right);
  const rank = (sorted.length - 1) * fraction;
  const lower = Math.floor(rank);
  return sorted[lower] + (sorted[Math.ceil(rank)] - sorted[lower]) * (rank - lower);
}

export function projectEpisode(episode, traceClosed = false) {
  const commands = [...episode.commands.values()].filter(record => record.dispatched)
    .sort((a, b) => a.dispatched.t_ns - b.dispatched.t_ns);
  const uses = new Map();
  const firstUse = new Map();
  for (const command of commands) {
    const sources = Array.isArray(command.dispatched.data.sources) ? command.dispatched.data.sources : [];
    const blended = sources.filter(source => source.weight > 0).length > 1;
    for (const source of sources) {
      if (!(source.weight > 0) || !Number.isInteger(source.step_index)) continue;
      const byStep = entry(uses, source.chunk_id);
      (byStep[source.step_index] ??= []).push({command, source, blended});
      if (command.consumed) {
        const previous = firstUse.get(source.chunk_id);
        if (!previous || command.consumed.t_ns < previous.t_ns) firstUse.set(source.chunk_id, command.consumed);
      }
    }
  }

  const chunks = [];
  for (const [id, stored] of episode.chunks.entries()) {
    const received = stored.received;
    if (!Array.isArray(received?.data.actions)) continue;
    const request = episode.requests.get(received.data.request_id);
    const observation = request?.start && episode.observations.get(request.start.data.observation_id);
    const first = firstUse.get(id);
    const discarded = new Map();
    for (const {data} of stored.discards ?? []) {
      if (!Number.isInteger(data.start) || !Number.isInteger(data.stop)) continue;
      const from = Math.max(0, data.start);
      const to = Math.min(received.data.actions.length, data.stop);
      for (let i = from; i < to; i++) discarded.set(i, data.reason);
    }
    const steps = received.data.actions.map((values, index) => {
      const contributions = uses.get(id)?.[index] ?? [];
      const confirmed = contributions.filter(use => use.command.consumed);
      let status;
      if (confirmed.some(use => use.blended)) status = "blended";
      else if (confirmed.length) status = "executed";
      else if (contributions.length) status = "sent";
      else if (discarded.has(index)) status = "discarded";
      else status = episode.end || traceClosed ? "unknown" : "pending";
      return {index, values, status, reason: discarded.get(index), contributions};
    });
    chunks.push({
      id, received, activated: stored.activated, steps, first,
      waitMs: elapsed(first, received), endToEndMs: elapsed(first, observation),
    });
  }
  chunks.sort((a, b) => a.received.t_ns - b.received.t_ns);

  const requests = [...episode.requests.entries()].map(([id, record]) => ({
    id, ...record, mode: record.start?.data.mode ?? record.finish?.data.mode,
    durationMs: elapsed(record.finish, record.start),
    serverMs: Number.isFinite(record.finish?.data.server_inference_ns)
      ? record.finish.data.server_inference_ns / 1e6 : null,
  })).sort((a, b) => (a.start?.t_ns ?? a.finish.t_ns) - (b.start?.t_ns ?? b.finish.t_ns));

  const samples = requests.filter(request => request.durationMs !== null && request.finish.data.status === "ok");
  const local = samples.filter(request => request.mode === "local").map(request => request.durationMs);
  const remote = samples.filter(request => request.mode === "remote").map(request => request.durationMs);
  return {
    chunks, activeChunks: activeChunkWindows(chunks, episode.end?.t_ns ?? episode.last),
    commands, requests, observations: [...episode.observations.values()], feedback: episode.feedback,
    confirmedCommands: commands.filter(command => command.consumed).length,
    localP95Ms: percentile(local, .95), remoteP95Ms: percentile(remote, .95),
    endToEndP95Ms: percentile(chunks.map(chunk => chunk.endToEndMs).filter(value => value !== null), .95),
  };
}
