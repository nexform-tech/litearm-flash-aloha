import assert from "node:assert/strict";
import test from "node:test";

import {Timeline, isUsedStep, projectEpisode} from "../src/occlusion_masking/inference/trace_web/timeline.mjs";

function fixture() {
  const timeline = new Timeline();
  let seq = 0;
  function emit(type, time, data) {
    timeline.append([{type, seq: ++seq, t_ns: time * 1e6, data: {episode_id: "e", ...data}}]);
  }
  function receive(id, start, mode = "local", activate = true) {
    emit("observation", start, {observation_id: id});
    emit("inference_started", start + 1, {request_id: id, observation_id: id, mode});
    emit("inference_finished", start + 5, {request_id: id, status: "ok", server_inference_ns: 2e6});
    emit("chunk_received", start + 5, {request_id: id, chunk_id: id, actions: Array.from({length: 8}, (_, i) => [i])});
    if (activate) emit("chunk_activated", start + 6, {chunk_id: id});
  }
  function send(id, time, sources, confirmation = true) {
    emit("command_dispatched", time, {command_id: id, values: [2], prediction: [2], sources});
    if (confirmation) emit("command_consumed", time + 1, {command_id: id});
  }
  return {emit, receive, send, view: closed => projectEpisode(timeline.episodes.get("e"), closed), timeline};
}

test("projects eight predicted steps as three executed and five replaced", () => {
  const run = fixture();
  run.receive("a", 0);
  for (let i = 0; i < 3; i++) run.send("cmd" + i, 8 + i * 3, [{chunk_id: "a", step_index: i, weight: 1}]);
  run.receive("b", 16);
  run.emit("chunk_discarded", 22, {chunk_id: "a", start: 3, stop: 8, reason: "replaced"});
  const view = run.view();
  assert.equal(view.chunks[0].steps.filter(step => step.status === "executed").length, 3);
  assert.deepEqual(view.chunks[0].steps.map(isUsedStep), [true, true, true, false, false, false, false, false]);
  assert.equal(view.chunks[0].steps.filter(step => step.status === "discarded" && step.reason === "replaced").length, 5);
  assert.equal(view.chunks[0].waitMs, 4);
  assert.equal(view.chunks[0].endToEndMs, 9);
  assert.equal(view.localP95Ms, 4);
  assert.equal(view.chunks[1].steps[0].status, "pending");
});

test("draws active windows from activation times and stops at the recorded episode end", () => {
  const run = fixture();
  run.receive("rejected", 0, "remote", false);
  run.receive("earlier response", 7, "remote", false);
  run.receive("first active", 14);
  run.emit("chunk_activated", 30, {chunk_id: "earlier response"});
  run.emit("episode_ended", 41, {reason: "episode_end"});
  run.emit("feedback", 45, {values: [7]});
  assert.deepEqual(run.view(true).activeChunks, [
    {id: "first active", startNs: 20e6, endNs: 30e6},
    {id: "earlier response", startNs: 30e6, endNs: 41e6},
  ]);
});

test("uses confirmed mixed steps, associates optional feedback and leaves missing steps unknown", () => {
  const run = fixture();
  run.receive("old", 0);
  run.receive("new", 10);
  const sources = [{chunk_id: "old", step_index: 2, weight: .25},
                   {chunk_id: "new", step_index: 0, weight: .75}];
  run.send("mixed", 18, sources);
  run.emit("feedback", 20, {command_id: "mixed", values: [1.5]});
  run.emit("episode_ended", 23, {reason: "episode_end"});
  const view = run.view(true);
  const old = view.chunks[0].steps[2];
  const newer = view.chunks[1].steps[0];
  assert.equal(old.status, "blended");
  assert.equal(newer.status, "blended");
  assert.deepEqual(old.contributions[0].command.dispatched.data.sources, sources);
  assert.equal(newer.contributions[0].command.feedback.data.values[0], 1.5);
  assert.equal(view.chunks[0].steps[1].status, "unknown");
});

test("counts command consumption during background inference and projects the ready window", () => {
  const run = fixture();
  run.receive("old", 0);
  run.emit("observation", 10, {observation_id: "o", control_step: 3});
  run.emit("inference_started", 12, {request_id: "r", observation_id: "o", mode: "local", background: true});
  const source = [{chunk_id: "old", step_index: 2, weight: 1}];
  run.send("start-edge", 11, source);
  run.send("during", 15, source);
  run.send("unconfirmed", 18, source, false);
  assert.equal(run.view().requests.find(request => request.id === "r").commandsDuring, 1);
  run.send("finish-edge", 19, source);
  run.emit("inference_finished", 20, {request_id: "r", status: "ok"});
  run.emit("chunk_received", 20, {request_id: "r", chunk_id: "new", actions: [[1], [2], [3], [4]]});
  run.send("while-ready", 25, source);
  assert.equal(run.view().chunks[1].readyUntilNs, 26e6);
  run.emit("chunk_activated", 32, {chunk_id: "new", control_step: 6, first_prediction_index: 3, window_steps: 1});
  run.send("handoff", 32, [{chunk_id: "new", step_index: 3, weight: 1}]);
  const view = run.view();
  const request = view.requests.find(request => request.id === "r");
  const chunk = view.chunks[1];
  assert.equal(request.background, true);
  assert.equal(request.commandsDuring, 1);
  assert.equal(chunk.observationStep, 3);
  assert.equal(chunk.readyUntilNs, 32e6);
  assert.equal(chunk.captureToReadyMs, 10);
  assert.equal(chunk.readyToActiveMs, 12);
  assert.equal(chunk.handoffGapMs, 7);
  assert.equal(view.commandGapP95Ms, 6.85);
  assert.equal(view.commandGapMaxMs, 7);
});

test("ends a ready interval at discard and counts recorded control faults", () => {
  const run = fixture();
  run.receive("short", 0, "local", false);
  run.emit("chunk_discarded", 15, {chunk_id: "short", start: 0, stop: 8, reason: "insufficient_horizon"});
  run.emit("control_ticks_missed", 22, {skipped: 2});
  run.emit("control_ticks_missed", 32, {skipped: 1});
  run.emit("action_buffer_exhausted", 40, {control_step: 7});
  run.emit("episode_ended", 41, {reason: "action_buffer_exhausted"});
  const view = run.view(true);
  assert.equal(view.missedTicks, 3);
  assert.equal(view.bufferUnderruns, 1);
  assert.equal(view.chunks[0].readyUntilNs, 15e6);
  assert.equal(view.chunks[0].handoffGapMs, null);
  assert.equal(view.commandGapMaxMs, null);
});

test("shows remote round trips, separates server timing and never invents execution feedback", () => {
  const run = fixture();
  run.receive("remote", 1, "remote");
  run.send("tx", 14, [{chunk_id: "remote", step_index: 0, weight: 1}], false);
  run.emit("feedback", 18, {values: [7]});
  const view = run.view(true);
  assert.equal(view.localP95Ms, null);
  assert.equal(view.remoteP95Ms, 4);
  assert.equal(view.requests[0].serverMs, 2);
  assert.equal(view.chunks[0].endToEndMs, null);
  assert.equal(view.chunks[0].steps[0].status, "sent");
  assert.equal(isUsedStep(view.chunks[0].steps[0]), false);
  assert.equal(view.commands[0].feedback, undefined);
  assert.equal(view.feedback.length, 1);
});

test("uses event timestamps with different arrival order and tracks missing sequence numbers", () => {
  const run = fixture();
  run.receive("a", 0);
  run.emit("command_consumed", 10, {command_id: "late-dispatch"});
  run.emit("command_dispatched", 9, {command_id: "late-dispatch", values: [1], prediction: [1],
                                     sources: [{chunk_id: "a", step_index: 1, weight: 1}]});
  run.timeline.append([{seq: run.timeline.lastSeq + 2, t_ns: 12e6, type: "new_event", data: {episode_id: "e"}}]);
  assert.equal(run.view().chunks[0].steps[1].status, "executed");
  assert.equal(run.view().confirmedCommands, 1);
  assert.equal(run.timeline.gaps, 1);
});
