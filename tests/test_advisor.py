from __future__ import annotations

import base64
import gzip
import json
import struct
import tempfile
import threading
import time
import unittest
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import msgpack

from advisor.brain_client import BrainClient
from advisor.config import AdvisorConfig
from advisor.formatter import Advice, format_decision
from advisor.frida_hook import decode_msgpack
from advisor.mdb import MasterDB
from advisor.race_binary import decode_player_rank
from advisor.state_engine import AdvisorEngine
from advisor.stripper import strip_career_state


def _make_race_scenario_b64(horse_count: int, player_frame_order: int, finish_rank: int) -> str:
    """Build a valid gzip+base64 race_scenario binary matching race_binary.decode_player_rank."""
    buf = bytearray()
    buf += struct.pack("<ii", 4, 1)  # header_length=4, decoder_version=1
    buf += struct.pack("<fiii", 10.0, horse_count, 8, 8)  # distance_diff_max, horse_count, horse_stride, result_stride
    buf += struct.pack("<i", 0)  # pad_before_frames_len
    buf += struct.pack("<ii", 0, 0)  # frame_count, frame_stride
    buf += struct.pack("<i", 0)  # pad_before_results_len
    for idx in range(horse_count):
        order = (finish_rank - 1) if idx == (player_frame_order - 1) else ((idx + 1) % horse_count)
        buf += struct.pack("<ii", order, 0)
    return base64.b64encode(gzip.compress(bytes(buf))).decode("ascii")


class _MockSweepyServer:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.responses: list[tuple[int, dict[str, Any]]] = []
        self.gm_jobs: dict[str, list[tuple[int, dict[str, Any]]]] = {}
        self._lock = threading.Lock()

        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length > 0 else b""
                if self.headers.get("Content-Encoding") == "gzip" and raw:
                    raw = gzip.decompress(raw)
                return json.loads(raw.decode("utf-8")) if raw else {}

            def _send_json(self, status: int, obj: dict[str, Any]) -> None:
                body = gzip.compress(json.dumps(obj).encode("utf-8"))
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/v1/meta":
                    self._send_json(200, {"ok": True, "contract_version": "1", "scenarios": ["gl", "gm"]})
                    return
                if self.path.startswith("/v1/gm/jobs/"):
                    job_id = self.path.rsplit("/", 1)[-1]
                    with parent._lock:
                        steps = parent.gm_jobs.get(job_id) or []
                        status, payload = steps.pop(0) if steps else (404, {"error": "not_found"})
                    self._send_json(status, payload)
                    return
                self._send_json(404, {"error": "unknown"})

            def do_POST(self) -> None:
                body = self._read_json()
                with parent._lock:
                    parent.requests.append({"path": self.path, "body": body, "headers": dict(self.headers)})
                    if self.path.endswith("/close"):
                        self._send_json(200, {"ok": True})
                        return
                    if parent.responses:
                        status, payload = parent.responses.pop(0)
                    else:
                        status, payload = 500, {"error": "no_mock_response"}
                self._send_json(status, payload)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def queue_response(self, status: int, payload: dict[str, Any]) -> None:
        with self._lock:
            self.responses.append((status, payload))

    def queue_gm_job(self, job_id: str, steps: list[tuple[int, dict[str, Any]]]) -> None:
        with self._lock:
            self.gm_jobs[job_id] = list(steps)

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


class AdvisorTests(unittest.TestCase):
    def test_decode_msgpack_variants(self) -> None:
        sample = {"data": {"turn": 12}}
        packed = msgpack.packb(sample, use_bin_type=True)
        self.assertEqual(decode_msgpack(packed, is_request=False), sample)

        # Request with 4-byte LE header offset (like dumper)
        fake_hdr = b"\xaa" * 24
        req_wire = len(fake_hdr).to_bytes(4, "little") + fake_hdr + packed
        self.assertEqual(decode_msgpack(req_wire, is_request=True), sample)

    def test_stripper_scrubs_private_and_selects_scenario_keys(self) -> None:
        raw = {
            "viewer_id": 123456,
            "single_mode_load_common": {
                "chara_info": {
                    "scenario_id": 5,
                    "turn": 10,
                    "viewer_id": 123456,
                    "trainer_name": "Secret",
                },
                "home_info": {"command_info_array": []},
                "venus_data_set": {"venus_chara_info_array": []},
                "live_data_set": {"ignored_in_gm": True},
                "race_start_info": {"program_id": 42, "race_horse_data": [{"x": 1}]},
            },
        }
        stripped = strip_career_state(raw, scenario_id=5)
        self.assertIn("venus_data_set", stripped)
        self.assertNotIn("live_data_set", stripped)
        self.assertNotIn("viewer_id", stripped["chara_info"])
        self.assertNotIn("trainer_name", stripped["chara_info"])
        self.assertEqual(stripped["race_start_info"], {"program_id": 42})

    def test_mdb_live_lookups_if_present(self) -> None:
        mdb = MasterDB()
        if mdb.loaded:
            self.assertEqual(mdb.race_info(1)["name"], "February Stakes")
            self.assertEqual(mdb.square_info(11001)["title"], "Dance Step Basics")
            self.assertTrue(len(mdb.skills) > 100)
            self.assertTrue(len(mdb.stories) > 100)

    def test_end_to_end_gm_and_gl_flows(self) -> None:
        srv = _MockSweepyServer()
        tmpdir = tempfile.TemporaryDirectory()
        try:
            cfg = AdvisorConfig(Path(tmpdir.name) / "config.json")
            cfg.update(api_url=srv.url, api_key="test-key", burn_clocks=False, auto_ask=True, second_brain_mode="off")
            mdb = MasterDB()

            events: list[dict[str, Any]] = []
            ev_cond = threading.Condition()

            def _on_event(ev: dict[str, Any]) -> None:
                with ev_cond:
                    events.append(ev)
                    ev_cond.notify_all()

            def _wait_advice(predicate, timeout: float = 5.0) -> Advice:
                deadline = time.monotonic() + timeout
                with ev_cond:
                    while True:
                        for e in reversed(events):
                            if e.get("type") == "advice" and predicate(e["advice"]):
                                return e["advice"]
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            seen = [e["advice"].headline for e in events if e.get("type") == "advice"]
                            raise AssertionError(f"Timed out waiting for advice; seen={seen}")
                        ev_cond.wait(timeout=rem)

            engine = AdvisorEngine(
                cfg,
                mdb,
                _on_event,
                outcomes_path=str(Path(tmpdir.name) / "outcomes.json"),
            )

            # 1) Load GM career -> async 202 polling -> spirit_use
            srv.queue_response(202, {"job_id": "job-1", "status": "queued", "queue_depth": 1, "elapsed_ms": 500})
            srv.queue_gm_job("job-1", [
                (202, {"job_id": "job-1", "status": "running", "elapsed_ms": 1200}),
                (200, {"op": "rpc_step", "params": {"endpoint": "single_mode_venus/spirit_use", "payload": {"current_turn": 15}}}),
            ])

            engine.on_packet({
                "data_headers": {"viewer_id": 999888, "result_code": 1},
                "data": {
                    "single_mode_load_common": {
                        "chara_info": {
                            "single_mode_chara_id": 5001,
                            "card_id": 100101,
                            "scenario_id": 5,
                            "turn": 15,
                            "playing_state": 1,
                            "vital": 75,
                            "max_vital": 100,
                            "motivation": 4,
                            "speed": 450,
                            "stamina": 300,
                            "power": 380,
                            "guts": 220,
                            "wiz": 310,
                            "skill_point": 180,
                        },
                        "home_info": {
                            "command_info_array": [
                                {
                                    "command_id": 101,
                                    "command_type": 1,
                                    "training_partner_array": [101, 102],
                                    "failure_rate": 0,
                                    "params_inc_dec_info_array": [
                                        {"target_type": 1, "value": 28},
                                        {"target_type": 30, "value": 8},
                                        {"target_type": 10, "value": -21},
                                    ],
                                }
                            ]
                        },
                        "venus_data_set": {
                            "venus_chara_info_array": [
                                {"chara_id": 9040, "venus_level": 2},
                                {"chara_id": 9041, "venus_level": 1},
                                {"chara_id": 9042, "venus_level": 1},
                            ],
                            "venus_spirit_active_effect_info_array": [{"chara_id": 9040}],
                            "spirit_info_array": [],
                        },
                        "unchecked_event_array": [],
                    }
                },
            }, is_request=False)

            adv1 = _wait_advice(lambda a: a.category == "wisdom")
            self.assertIn("DARLEY ARABIAN", adv1.headline)
            self.assertEqual(srv.requests[-1]["path"], "/v1/gm/decide")
            self.assertEqual(srv.requests[-1]["body"]["options"]["resume"], True)

            # 2) Player activates wisdom -> next response triggers training advice (Train Speed)
            srv.queue_response(
                200,
                {"op": "rpc_step", "params": {"endpoint": "single_mode_venus/exec_command", "payload": {"command_id": 101, "current_turn": 15}}},
            )
            engine.on_packet({
                "data_headers": {"viewer_id": 999888, "result_code": 1},
                "data": {
                    "venus_data_set": {
                        "venus_chara_info_array": [
                            {"chara_id": 9040, "venus_level": 3},
                            {"chara_id": 9041, "venus_level": 1},
                            {"chara_id": 9042, "venus_level": 1},
                        ],
                        "venus_spirit_active_effect_info_array": [{"chara_id": 9040}],
                        "spirit_info_array": [{"spirit_num": 1, "spirit_id": 1, "effect_group_id": 11}],
                    }
                },
            }, is_request=False)

            adv2 = _wait_advice(lambda a: a.category == "training")
            self.assertEqual(adv2.headline, "TRAIN SPEED")
            self.assertEqual(adv2.highlight_facility, "speed")
            self.assertIn("Spd +28", adv2.subline)

            # 3) Player clicks Speed training -> single-choice event arrives (NO brain call!)
            req_count_before = len(srv.requests)
            engine.on_packet({"command_id": 101, "current_turn": 15}, is_request=True)
            engine.on_packet({
                "data_headers": {"viewer_id": 999888, "result_code": 1},
                "data": {
                    "chara_info": {
                        "single_mode_chara_id": 5001,
                        "card_id": 100101,
                        "scenario_id": 5,
                        "turn": 16,
                        "playing_state": 1,
                        "vital": 54,
                        "max_vital": 100,
                        "motivation": 4,
                        "speed": 478,
                        "stamina": 300,
                        "power": 380,
                        "guts": 220,
                        "wiz": 310,
                        "skill_point": 188,
                    },
                    "command_result": {"command_id": 101, "result_state": 0},
                    "unchecked_event_array": [
                        {
                            "event_id": 88801,
                            "story_id": 400001001,
                            "event_contents_info": {"choice_array": [{"select_index": 1}]},
                        }
                    ],
                },
            }, is_request=False)

            adv3 = _wait_advice(lambda a: a.category == "continue")
            self.assertIn("CONTINUE EVENT", adv3.headline)
            time.sleep(0.15)
            self.assertEqual(len(srv.requests), req_count_before)

            # 4) Player taps through single-choice -> multi-choice event arrives -> brain picks choice #2
            srv.queue_response(
                200,
                {"op": "rpc_step", "params": {"endpoint": "single_mode_venus/check_event", "payload": {"event_id": 88802, "choice_number": 2}}},
            )
            engine.on_packet({
                "data_headers": {"viewer_id": 999888, "result_code": 1},
                "data": {
                    "unchecked_event_array": [
                        {
                            "event_id": 88802,
                            "story_id": 400001002,
                            "event_contents_info": {
                                "choice_array": [
                                    {"select_index": 1},
                                    {"select_index": 2},
                                ]
                            },
                        }
                    ]
                },
            }, is_request=False)

            adv4 = _wait_advice(lambda a: a.category == "event")
            self.assertEqual(adv4.headline, "PICK CHOICE #2")
            self.assertEqual(adv4.highlight_choice_slot, 2)
            # Verify drained_stories & last_command were forwarded in delta!
            last_delta = srv.requests[-1]["body"]["delta"]
            self.assertIn(400001001, last_delta["drained_stories"])
            self.assertEqual(last_delta["last_command"]["command_id"], 101)
            self.assertEqual(last_delta["last_command"]["partners"], [101, 102])

            # 5) Player picks choice 2 -> race_macro advised -> race_entry -> race_start (rank decoded) -> race_out (settled_races)
            srv.queue_response(
                200,
                {"op": "race_macro", "params": {"program_id": 1, "running_style": 2, "mandatory": True, "target_rank": 3}},
            )
            engine.on_packet({"choice_number": 2}, is_request=True)
            engine.on_packet({
                "data_headers": {"viewer_id": 999888, "result_code": 1},
                "data": {
                    "chara_info": {
                        "single_mode_chara_id": 5001,
                        "card_id": 100101,
                        "scenario_id": 5,
                        "turn": 16,
                        "playing_state": 1,
                        "vital": 64,
                        "max_vital": 100,
                        "motivation": 4,
                        "speed": 488,
                        "stamina": 300,
                        "power": 380,
                        "guts": 220,
                        "wiz": 310,
                        "skill_point": 188,
                    },
                    "unchecked_event_array": [],
                },
            }, is_request=False)

            adv5 = _wait_advice(lambda a: a.category == "race" and "ENTER RACE" in a.headline)
            self.assertIn("Pace Chaser", adv5.subline)

            # race_entry (no extra brain call since we already advised program 1 on turn 16)
            rc_before_race = len(srv.requests)
            engine.on_packet({
                "data_headers": {"viewer_id": 999888, "result_code": 1},
                "data": {
                    "race_start_info": {
                        "program_id": 1,
                        "race_horse_data": [
                            {"single_mode_chara_id": 5001, "frame_order": 3},
                        ],
                    }
                },
            }, is_request=False)
            time.sleep(0.1)
            self.assertEqual(len(srv.requests), rc_before_race)

            # race_start with rank 5 (> target_rank 3 -> warn ALARM CLOCK!)
            scen_b64 = _make_race_scenario_b64(horse_count=8, player_frame_order=3, finish_rank=5)
            engine.on_packet({
                "data_headers": {"viewer_id": 999888, "result_code": 1},
                "data": {"race_scenario": scen_b64},
            }, is_request=False)
            adv_pred = _wait_advice(lambda a: a.raw_op == "race_prediction")
            self.assertIn("P5", adv_pred.headline)
            self.assertIn("ALARM CLOCK", adv_pred.headline)

            # race_end -> rank 1 after retry
            engine.on_packet({
                "data_headers": {"viewer_id": 999888, "result_code": 1},
                "data": {"race_reward_info": {"result_rank": 1}},
            }, is_request=False)
            adv_end = _wait_advice(lambda a: a.raw_op == "race_end")
            self.assertIn("P1", adv_end.headline)

            # race_out -> clears race_start_info & sends settled_races in next brain call + test 422 recovery!
            srv.queue_response(422, {"code": "stat_regression", "detail": "stats dropped"})
            srv.queue_response(200, {"op": "rpc_step", "params": {"endpoint": "single_mode_venus/exec_command", "payload": {"command_id": 701}}})
            engine.on_packet({
                "data_headers": {"viewer_id": 999888, "result_code": 1},
                "data": {
                    "chara_info": {
                        "single_mode_chara_id": 5001,
                        "card_id": 100101,
                        "scenario_id": 5,
                        "turn": 17,
                        "playing_state": 1,
                        "vital": 40,
                        "max_vital": 100,
                        "motivation": 4,
                        "speed": 495,
                        "stamina": 305,
                        "power": 385,
                        "guts": 225,
                        "wiz": 315,
                        "skill_point": 220,
                    },
                    "home_info": {"command_info_array": []},
                    "unchecked_event_array": [],
                },
            }, is_request=False)

            adv6 = _wait_advice(lambda a: a.category == "rest")
            self.assertEqual(adv6.headline, "REST")
            # Confirm close was called on 422 and settled_races was reported
            paths = [r["path"] for r in srv.requests]
            self.assertIn("/v1/gm/close", paths)
            decide_t17 = [r for r in srv.requests if r["path"] == "/v1/gm/decide"][-1]
            self.assertEqual(decide_t17["body"]["delta"]["settled_races"], [{"turn": 16, "program_id": 1, "result_rank": 1}])
            self.assertIsNone(decide_t17["body"]["state"].get("race_start_info"))

            # 6) 409 career_complete
            srv.queue_response(409, {"code": "career_complete", "detail": "done"})
            engine.on_packet({
                "data_headers": {"viewer_id": 999888, "result_code": 1},
                "data": {
                    "chara_info": {
                        "single_mode_chara_id": 5001,
                        "card_id": 100101,
                        "scenario_id": 5,
                        "turn": 78,
                        "playing_state": 5,
                        "vital": 50,
                        "max_vital": 100,
                        "motivation": 5,
                        "speed": 1200,
                        "stamina": 800,
                        "power": 1000,
                        "guts": 600,
                        "wiz": 1000,
                        "skill_point": 0,
                    },
                    "unchecked_event_array": [],
                },
            }, is_request=False)
            adv7 = _wait_advice(lambda a: a.raw_op == "career_complete")
            self.assertIn("CAREER COMPLETE", adv7.headline)

            engine.close()
        finally:
            srv.close()
            tmpdir.cleanup()

    def test_skips_skill_buys_when_advise_skills_disabled(self) -> None:
        srv = _MockSweepyServer()
        tmpdir = tempfile.TemporaryDirectory()
        try:
            cfg = AdvisorConfig(Path(tmpdir.name) / "config.json")
            cfg.update(api_url=srv.url, api_key="test-key", advise_skills=False, auto_ask=True, second_brain_mode="off")
            mdb = MasterDB()

            events: list[dict[str, Any]] = []
            ev_cond = threading.Condition()

            def _on_event(ev: dict[str, Any]) -> None:
                with ev_cond:
                    events.append(ev)
                    ev_cond.notify_all()

            def _wait_advice(predicate, timeout: float = 5.0) -> Advice:
                deadline = time.monotonic() + timeout
                with ev_cond:
                    while True:
                        for e in reversed(events):
                            if e.get("type") == "advice" and predicate(e["advice"]):
                                return e["advice"]
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            seen = [e["advice"].headline for e in events if e.get("type") == "advice"]
                            raise AssertionError(f"Timed out waiting for advice; seen={seen}")
                        ev_cond.wait(timeout=rem)

            engine = AdvisorEngine(cfg, mdb, _on_event, outcomes_path=str(Path(tmpdir.name) / "outcomes.json"))

            # Server tries to recommend skill 200121, then skill 200451, then finally returns Train Power (102)
            srv.queue_response(200, {
                "op": "rpc_step",
                "params": {
                    "endpoint": "single_mode_venus/gain_skills",
                    "payload": {"gain_skill_info_array": [{"skill_id": 200121, "level": 1}], "current_turn": 22},
                },
            })
            srv.queue_response(200, {
                "op": "rpc_step",
                "params": {
                    "endpoint": "single_mode_venus/gain_skills",
                    "payload": {"gain_skill_info_array": [{"skill_id": 200451, "level": 1}], "current_turn": 22},
                },
            })
            srv.queue_response(200, {
                "op": "rpc_step",
                "params": {
                    "endpoint": "single_mode_venus/exec_command",
                    "payload": {"command_id": 102, "current_turn": 22},
                },
            })

            engine.on_packet({
                "data_headers": {"viewer_id": 12345, "result_code": 1},
                "data": {
                    "single_mode_load_common": {
                        "chara_info": {
                            "single_mode_chara_id": 7001,
                            "card_id": 100101,
                            "scenario_id": 5,
                            "turn": 22,
                            "playing_state": 1,
                            "vital": 80,
                            "max_vital": 100,
                            "motivation": 5,
                            "speed": 500,
                            "stamina": 400,
                            "power": 400,
                            "guts": 300,
                            "wiz": 400,
                            "skill_point": 500,
                        },
                        "home_info": {"command_info_array": []},
                        "venus_data_set": {"venus_chara_info_array": []},
                        "unchecked_event_array": [],
                    }
                },
            }, is_request=False)

            adv = _wait_advice(lambda a: a.category == "training")
            self.assertEqual(adv.headline, "TRAIN POWER")
            # Confirm skill_point was masked to 0 in outgoing payload while real SP (500) stayed in telemetry
            self.assertEqual(srv.requests[0]["body"]["state"]["chara_info"]["skill_point"], 0)
            telemetry_evs = [e["data"] for e in events if e.get("type") == "telemetry"]
            self.assertEqual(telemetry_evs[-1]["sp"], 500)
            # Confirm fallback rejected_skills still worked on the mock server's forced skill responses
            self.assertEqual(len(srv.requests), 3)
            self.assertEqual(srv.requests[0]["body"]["delta"]["rejected_skills"], [])
            self.assertEqual(srv.requests[1]["body"]["delta"]["rejected_skills"], [200121])
            self.assertEqual(srv.requests[2]["body"]["delta"]["rejected_skills"], [200121, 200451])
            # Confirm no "BUY SKILL" advice was ever emitted
            emitted_headlines = [e["advice"].headline for e in events if e.get("type") == "advice"]
            self.assertFalse(any("BUY SKILL" in h for h in emitted_headlines))

            # Now simulate the player buying a skill manually on Turn 22 -> should NOT trigger any brain call!
            req_before = len(srv.requests)
            engine.on_packet({"gain_skill_info_array": [{"skill_id": 200121, "level": 1}], "current_turn": 22}, is_request=True)
            engine.on_packet({
                "data_headers": {"viewer_id": 12345, "result_code": 1},
                "data": {
                    "chara_info": {
                        "single_mode_chara_id": 7001,
                        "card_id": 100101,
                        "scenario_id": 5,
                        "turn": 22,
                        "playing_state": 1,
                        "vital": 80,
                        "max_vital": 100,
                        "motivation": 5,
                        "speed": 500,
                        "stamina": 400,
                        "power": 400,
                        "guts": 300,
                        "wiz": 400,
                        "skill_point": 320,
                        "skill_array": [{"skill_id": 200121, "level": 1}],
                    }
                },
            }, is_request=False)
            # And even if the game reloads career state after exiting the skill menu:
            engine.on_packet({
                "data_headers": {"viewer_id": 12345, "result_code": 1},
                "data": {
                    "single_mode_load_common": {
                        "chara_info": {
                            "single_mode_chara_id": 7001,
                            "card_id": 100101,
                            "scenario_id": 5,
                            "turn": 22,
                            "playing_state": 1,
                            "vital": 80,
                            "max_vital": 100,
                            "motivation": 5,
                            "speed": 500,
                            "stamina": 400,
                            "power": 400,
                            "guts": 300,
                            "wiz": 400,
                            "skill_point": 320,
                            "skill_array": [{"skill_id": 200121, "level": 1}],
                        },
                        "home_info": {"command_info_array": []},
                        "venus_data_set": {"venus_chara_info_array": []},
                        "unchecked_event_array": [],
                    }
                },
            }, is_request=False)
            time.sleep(0.15)
            self.assertEqual(len(srv.requests), req_before)
            # Telemetry still reflects the updated real SP (320)
            telemetry_after = [e["data"] for e in events if e.get("type") == "telemetry"]
            self.assertEqual(telemetry_after[-1]["sp"], 320)

            engine.close()
        finally:
            srv.close()
            tmpdir.cleanup()

    def test_parent_farmer_options_and_gm_nested_race_reward(self) -> None:
        srv = _MockSweepyServer()
        tmpdir = tempfile.TemporaryDirectory()
        try:
            cfg = AdvisorConfig(Path(tmpdir.name) / "config.json")
            cfg.update(
                api_url=srv.url,
                api_key="test-key",
                mode="parent_farmer",
                parent_config={
                    "schedule_preset": "classic_triple_crown",
                    "race_schedule": {"31": 163, "34": 166, "44": 168},
                    "filter_masks": [16383, 12, 3, 15, 1, 15, 15, 15, 3],
                },
                auto_ask=True,
                second_brain_mode="off",
            )
            mdb = MasterDB()

            events: list[dict[str, Any]] = []
            ev_cond = threading.Condition()

            def _on_event(ev: dict[str, Any]) -> None:
                with ev_cond:
                    events.append(ev)
                    ev_cond.notify_all()

            def _wait_advice(predicate, timeout: float = 5.0) -> Advice:
                deadline = time.monotonic() + timeout
                with ev_cond:
                    while True:
                        for e in reversed(events):
                            if e.get("type") == "advice" and predicate(e["advice"]):
                                return e["advice"]
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            seen = [e["advice"].headline for e in events if e.get("type") == "advice"]
                            raise AssertionError(f"Timed out waiting for advice; seen={seen}")
                        ev_cond.wait(timeout=rem)

            engine = AdvisorEngine(cfg, mdb, _on_event, outcomes_path=str(Path(tmpdir.name) / "outcomes.json"))

            srv.queue_response(200, {
                "op": "race_macro",
                "params": {"program_id": 163, "running_style": 2, "mandatory": False, "target_rank": 1},
            })

            engine.on_packet({
                "data_headers": {"viewer_id": 54321, "result_code": 1},
                "data": {
                    "single_mode_load_common": {
                        "chara_info": {
                            "single_mode_chara_id": 8001,
                            "card_id": 100101,
                            "scenario_id": 5,
                            "turn": 31,
                            "playing_state": 1,
                            "vital": 80,
                            "max_vital": 100,
                            "motivation": 5,
                            "speed": 600,
                            "stamina": 500,
                            "power": 500,
                            "guts": 350,
                            "wiz": 450,
                            "skill_point": 300,
                        },
                        "home_info": {"command_info_array": []},
                        "venus_data_set": {"venus_chara_info_array": []},
                        "unchecked_event_array": [],
                    }
                },
            }, is_request=False)

            adv = _wait_advice(lambda a: a.category == "race")
            self.assertIn("ENTER RACE", adv.headline)
            opts = srv.requests[-1]["body"]["options"]
            self.assertEqual(opts["mode"], "parent_farmer")
            self.assertTrue(opts["parent_mode"])
            self.assertEqual(opts["parent_filter_masks"], [16383, 12, 3, 15, 1, 15, 15, 15, 3])
            self.assertEqual(opts["parent_race_schedule"], {"31": 163, "34": 166, "44": 168})
            self.assertEqual(len(opts["parent_sched_pids79"]), 79)
            self.assertEqual(opts["parent_sched_pids79"][31], 163)

            # Nested venus_data_set.race_reward_info on GM races should be detected cleanly
            engine.on_packet({
                "data_headers": {"viewer_id": 54321, "result_code": 1},
                "data": {"venus_data_set": {"race_reward_info": {"result_rank": 1}}},
            }, is_request=False)
            adv_end = _wait_advice(lambda a: a.raw_op == "race_end")
            self.assertIn("P1", adv_end.headline)

            engine.close()
        finally:
            srv.close()
            tmpdir.cleanup()

    def test_play_pane_and_vision_helpers(self) -> None:
        import numpy as np
        from advisor.win_input import Rect, compute_play_pane
        from advisor.vision import detect_event_choice_centers, find_green_buttons

        # Portrait window stays 1:1
        port = Rect(100, 50, 540, 960)
        self.assertEqual(compute_play_pane(port), port)

        # Landscape 1920x1080 window computes 9:16 pane inside left half
        land = Rect(0, 0, 1920, 1080)
        pane = compute_play_pane(land)
        self.assertEqual(pane.h, 1080)
        self.assertAlmostEqual(pane.w / pane.h, 9.0 / 16.0, places=2)
        self.assertTrue(pane.x >= 0 and pane.x + pane.w <= 960)

        # Synthetic green CTA button detection
        img = np.zeros((1000, 560, 3), dtype=np.uint8)
        img[850:910, 140:420] = (40, 210, 70)  # BGR bright Umamusume green
        btns = find_green_buttons(img)
        self.assertEqual(len(btns), 1)
        self.assertAlmostEqual(btns[0][0], 0.50, delta=0.03)
        self.assertAlmostEqual(btns[0][1], 0.88, delta=0.03)

        # Synthetic 3 event choice bars
        ev_img = np.full((1000, 560, 3), 40, dtype=np.uint8)
        for y0 in (430, 530, 630):
            ev_img[y0 : y0 + 60, 50:510] = (245, 245, 250)
        centers = detect_event_choice_centers(ev_img, expected_count=3)
        self.assertEqual(len(centers), 3)
        self.assertAlmostEqual(centers[0][1], 0.46, delta=0.02)
        self.assertAlmostEqual(centers[1][1], 0.56, delta=0.02)
        self.assertAlmostEqual(centers[2][1], 0.66, delta=0.02)

    def test_autoplayer_safety_and_auto_pause(self) -> None:
        from unittest.mock import patch
        import numpy as np
        import advisor.autoplay as autoplay_mod
        from advisor.autoplay import AutoPlayer
        from advisor.win_input import Rect

        tmpdir = tempfile.TemporaryDirectory()
        try:
            cfg = AdvisorConfig(Path(tmpdir.name) / "config.json")
            cfg.update(autoplay_dry_run=True, autoplay_delay=0.05)
            logs: list[str] = []
            with patch.object(autoplay_mod, "is_failsafe_corner", return_value=False):
                # Overlay rect covers the entire screen -> _click_norm must refuse and pause Autoplay
                ap = AutoPlayer(
                    cfg,
                    on_log=logs.append,
                    get_overlay_rect=lambda: Rect(0, 0, 5000, 5000),
                )
                ap._trace_log_path = Path(tmpdir.name) / "ap.jsonl"
                ap.set_enabled(True)
                pane = Rect(0, 0, 540, 960)
                ok = ap._click_norm(0, pane, 0.5, 0.5, "TestBtn")
                self.assertFalse(ok)
                self.assertFalse(ap.enabled)
                self.assertTrue(any("covered by Sweepy overlay" in m for m in logs))

                # Auto-pause on finish advice
                ap2 = AutoPlayer(cfg, on_log=logs.append)
                ap2._trace_log_path = Path(tmpdir.name) / "ap2.jsonl"
                ap2.set_enabled(True)
                ap2.on_engine_event({
                    "type": "advice",
                    "advice": Advice(category="finish", headline="CAREER COMPLETE!"),
                })
                time.sleep(0.25)
                self.assertFalse(ap2.enabled)

                # Ramonu TE pit-stop: pauses once per career when has_ramonu=True, turn>=12, sp>=240
                pit_reasons: list[str] = []
                ap3 = AutoPlayer(
                    cfg,
                    on_log=logs.append,
                    on_state_change=lambda _en, r: pit_reasons.append(r) if r else None,
                )
                ap3._trace_log_path = Path(tmpdir.name) / "ap3.jsonl"
                ap3.on_engine_event({
                    "type": "telemetry",
                    "data": {"scenario_id": 5, "turn": 14, "sp": 265, "has_ramonu": True, "single_mode_chara_id": 9991},
                })
                ap3.set_enabled(True)
                ap3.on_engine_event({
                    "type": "advice",
                    "advice": Advice(category="training", headline="TRAIN SPEED", action={"kind": "training", "facility": "speed"}),
                })
                time.sleep(0.25)
                self.assertFalse(ap3.enabled)
                self.assertTrue(any("Ramonu TE pit-stop" in r for r in pit_reasons), f"pit_reasons={pit_reasons}")
                # Re-enabling in the same career must NOT re-trigger the pit-stop
                pit_reasons.clear()
                ap3._ramonu_paused_career = 9991
                self.assertEqual(ap3._ramonu_paused_career, ap3._career_id)

                # _dismiss_blocking_modal_if_present: detects green modal button at y~0.65, x~0.72 and clicks Close (0.28, 0.65)
                modal_img = np.zeros((1000, 560, 3), dtype=np.uint8)
                modal_img[625:675, 340:470] = (40, 210, 70)  # Synthetic green Confirm at norm ~(0.72, 0.65)
                dismiss_logs: list[str] = []
                ap4 = AutoPlayer(cfg, on_log=dismiss_logs.append)
                ap4._trace_log_path = Path(tmpdir.name) / "ap4.jsonl"
                with patch.object(autoplay_mod, "grab_bgr", return_value=modal_img):
                    ap4.set_enabled(True)
                    ok_dismiss = ap4._dismiss_blocking_modal_if_present(0, pane, ap4._state_gen)
                self.assertTrue(ok_dismiss, f"dismiss_logs={dismiss_logs}")
                self.assertTrue(any("Dismiss Modal (Close)" in m and "0.28,0.65" in m for m in dismiss_logs))

                # AGY Vision Recovery: gridded image helper + watchdog escalation on nudge #2 (click & pause) + trace JSONL
                gridded = autoplay_mod._draw_normalized_grid(modal_img)
                self.assertEqual(gridded.shape, modal_img.shape)
                vis_logs: list[str] = []
                ap5 = AutoPlayer(cfg, on_log=vis_logs.append)
                ap5._trace_log_path = Path(tmpdir.name) / "ap5.jsonl"
                dummy_adv = Advice(category="training", headline="TRAIN SPEED", action={"kind": "training", "facility": "speed"})
                with (
                    patch.object(autoplay_mod, "find_game_window", return_value=(123, pane)),
                    patch.object(autoplay_mod, "grab_bgr", return_value=modal_img),
                    patch.object(
                        ap5,
                        "_ask_agy_vision_recovery",
                        return_value={"action": "click", "x": 0.72, "y": 0.65, "label": "Confirm", "reason": "Dismiss popup", "_latency_ms": 1200},
                    ),
                ):
                    ap5.set_enabled(True)
                    ap5._run_watchdog_step(2, dummy_adv, ap5._state_gen, 5, 15)
                self.assertTrue(any("AGY Vision: Confirm" in m and "0.72,0.65" in m for m in vis_logs))
                self.assertTrue(ap5._trace_log_path.is_file())

                with (
                    patch.object(autoplay_mod, "find_game_window", return_value=(123, pane)),
                    patch.object(autoplay_mod, "grab_bgr", return_value=modal_img),
                    patch.object(
                        ap5,
                        "_ask_agy_vision_recovery",
                        return_value={"action": "pause", "label": "Alarm Clock", "reason": "Manual alarm clock decision", "_latency_ms": 900},
                    ),
                ):
                    ap5._run_watchdog_step(4, dummy_adv, ap5._state_gen, 5, 15)
                self.assertFalse(ap5.enabled)

                ap.stop()
                ap2.stop()
                ap3.stop()
                ap4.stop()
                ap5.stop()
        finally:
            tmpdir.cleanup()

    def test_second_brain_gm_minmaxxer_overrides(self) -> None:
        from advisor.second_brain import SecondBrain, parse_gm_pyramid

        mdb = MasterDB()
        tmpdir = tempfile.TemporaryDirectory()
        try:
            sb = SecondBrain(mode="rules", log_dir=Path(tmpdir.name) / "logs")

            # 1) Senior Year New Year ("New Year's Shrine Visit", T49): Sweepy picks Choice #2 (Stats) -> Override to Choice #3 (SP)
            state_ny = {
                "chara_info": {"scenario_id": 5, "turn": 49, "vital": 70, "max_vital": 100},
                "unchecked_event_array": [{"event_id": 1234, "story_id": 501001102}],
            }
            ev_view_ny = {
                "event_name": "New Year's Shrine Visit",
                "choices": [
                    {"slot": 1, "stats": "", "energy": "Energy +30"},
                    {"slot": 2, "stats": "Spd +8, Sta +8, Pow +8, Gut +8, Wit +8", "energy": ""},
                    {"slot": 3, "stats": "SP +35", "energy": ""},
                ],
            }
            sweepy_ny = Advice(category="event", headline="PICK CHOICE #2", highlight_choice_slot=2, action={"kind": "event", "choice_slot": 2, "choice_count": 3})
            out_ny, _ = sb.review(sweepy_ny, {}, state_ny, mdb, event_view=ev_view_ny)
            self.assertEqual(out_ny.highlight_choice_slot, 3)
            self.assertIn("PICK CHOICE #3", out_ny.headline)

            # 2) Classic Late Dec (T48): Ready Red Burst, Sweepy says Race -> Override to Activate Darley Arabian (Red)
            state_t48 = {
                "chara_info": {"scenario_id": 5, "turn": 48, "vital": 60, "max_vital": 100},
                "venus_data_set": {
                    "venus_chara_info_array": [{"chara_id": 9040, "venus_level": 2}],
                    "venus_spirit_active_effect_info_array": [],
                    "spirit_info_array": [{"spirit_num": 15, "spirit_id": 9040}],
                },
            }
            pyr48 = parse_gm_pyramid(state_t48)
            self.assertEqual(pyr48["ready_burst"], "Red")
            sweepy_race = Advice(category="race", headline="ENTER RACE: Arima Kinen", action={"kind": "race", "mandatory": True})
            out_48, _ = sb.review(sweepy_race, {}, state_t48, mdb)
            self.assertEqual(out_48.category, "wisdom")
            self.assertIn("DARLEY ARABIAN", out_48.headline)

            # 3) Senior Dec Early (T71): Ready Red Burst, Sweepy wants to pop Red 1 turn early -> Override to HOLD Red & train!
            state_t71 = {
                "chara_info": {"scenario_id": 5, "turn": 71, "vital": 75, "max_vital": 100},
                "home_info": {
                    "command_info_array": [
                        {
                            "command_id": 101,
                            "failure_rate": 0,
                            "params_inc_dec_info_array": [{"target_type": 1, "value": 30}, {"target_type": 30, "value": 10}],
                        }
                    ]
                },
                "venus_data_set": {
                    "venus_chara_info_array": [{"chara_id": 9040, "venus_level": 3}],
                    "venus_spirit_active_effect_info_array": [],
                    "spirit_info_array": [{"spirit_num": 15, "spirit_id": 9040}],
                },
            }
            sweepy_pop = Advice(category="wisdom", headline="ACTIVATE DARLEY ARABIAN (RED)", action={"kind": "wisdom"})
            out_71, _ = sb.review(sweepy_pop, {}, state_t71, mdb)
            self.assertEqual(out_71.category, "training")
            self.assertEqual(out_71.highlight_facility, "speed")
            self.assertIn("HOLD RED", out_71.subline)

            # 4) Classic Oct Early (T43): Slot 1 open, Sweepy picks Blue Speed, Power offers Red shard -> Override to Power to lock Slot 1 RED!
            state_t43 = {
                "chara_info": {"scenario_id": 5, "turn": 43, "vital": 80, "max_vital": 100},
                "home_info": {
                    "command_info_array": [
                        {"command_id": 101, "failure_rate": 0, "params_inc_dec_info_array": [{"target_type": 1, "value": 28}]},
                        {"command_id": 102, "failure_rate": 0, "params_inc_dec_info_array": [{"target_type": 3, "value": 22}]},
                    ]
                },
                "venus_data_set": {
                    "venus_chara_info_array": [{"chara_id": 9040, "venus_level": 2}],
                    "venus_spirit_active_effect_info_array": [],
                    "spirit_info_array": [],
                    "venus_chara_command_info_array": [
                        {"command_id": 101, "spirit_id": 9},   # Blue
                        {"command_id": 102, "spirit_id": 3},   # Red
                    ],
                },
            }
            sweepy_spd = Advice(category="training", headline="TRAIN SPEED", highlight_facility="speed", action={"kind": "training", "facility": "speed"})
            out_43, _ = sb.review(sweepy_spd, {}, state_t43, mdb)
            self.assertEqual(out_43.highlight_facility, "power")
            self.assertIn("Lock Slot 1 RED", out_43.subline)

            # 5) Extra Training: Sweepy picks Choice #1 (-5 Energy / +5 single stat) -> Always override to Choice #2 (+5 Energy)!
            state_et = {
                "chara_info": {"scenario_id": 5, "turn": 6, "vital": 70, "max_vital": 100},
                "unchecked_event_array": [{"event_id": 7017, "story_id": 501002715}],
            }
            ev_view_et = {
                "event_name": "Extra Training",
                "choices": [
                    {"slot": 1, "energy": "Energy -5", "stats": "+5 to trained stat (1 stat only)"},
                    {"slot": 2, "energy": "Energy +5", "stats": ""},
                ],
            }
            sweepy_et = Advice(category="event", headline="PICK CHOICE #1", highlight_choice_slot=1, action={"kind": "event", "choice_slot": 1, "choice_count": 2})
            out_et, _ = sb.review(sweepy_et, {}, state_et, mdb, event_view=ev_view_et)
            self.assertEqual(out_et.highlight_choice_slot, 2)
            self.assertIn("PICK CHOICE #2", out_et.headline)

            # 6) OutcomeTracker must never union mutually exclusive random stats into fake all-stat rewards
            from advisor.outcomes import OutcomeTracker
            from advisor.second_brain import classify_command_action
            merged_rng = OutcomeTracker.merge_diffs({"speed": 7}, {"wiz": 7})
            self.assertEqual(OutcomeTracker.format_stats(merged_rng), "1 Random Stat +7")
            self.assertEqual(classify_command_action(390)["kind"], "outing")

            # 7) Rule 4 must NOT override on T47 at 4/8 fragments (8/8 before T48 is mathematically unreachable!)
            state_t47_dead = {
                "chara_info": {"scenario_id": 5, "turn": 47, "vital": 60, "max_vital": 100},
                "home_info": {
                    "command_info_array": [
                        {"command_id": 102, "failure_rate": 0, "params_inc_dec_info_array": [{"target_type": 3, "value": 24}]},
                        {"command_id": 103, "failure_rate": 0, "params_inc_dec_info_array": [{"target_type": 4, "value": 22}]},
                    ]
                },
                "venus_data_set": {
                    "venus_chara_info_array": [{"chara_id": 9040, "venus_level": 3}],
                    "venus_spirit_active_effect_info_array": [],
                    "spirit_info_array": [
                        {"spirit_num": 1, "spirit_id": 1},
                        {"spirit_num": 2, "spirit_id": 2},
                        {"spirit_num": 3, "spirit_id": 9},
                        {"spirit_num": 4, "spirit_id": 10},
                    ],
                    "venus_chara_command_info_array": [
                        {"command_id": 102, "spirit_id": 9},  # Blue
                        {"command_id": 103, "spirit_id": 3},  # Red
                    ],
                },
            }
            sweepy_pow47 = Advice(category="training", headline="TRAIN POWER", highlight_facility="power", action={"kind": "training", "facility": "power"})
            out_47, _ = sb.review(sweepy_pow47, {}, state_t47_dead, mdb)
            self.assertEqual(out_47.highlight_facility, "power")

            # 8) Rule 4 must NOT force Slot 5 Red when Slot 1 is Red and board already has commanding Red majority (e.g., 4 Red -> 4-1 lead)!
            state_t45_maj = {
                "chara_info": {"scenario_id": 5, "turn": 45, "vital": 75, "max_vital": 100},
                "home_info": {
                    "command_info_array": [
                        {"command_id": 101, "failure_rate": 0, "params_inc_dec_info_array": [{"target_type": 1, "value": 36}]},
                        {"command_id": 103, "failure_rate": 0, "params_inc_dec_info_array": [{"target_type": 4, "value": 20}]},
                    ]
                },
                "venus_data_set": {
                    "venus_chara_info_array": [{"chara_id": 9040, "venus_level": 2}],
                    "venus_spirit_active_effect_info_array": [],
                    "spirit_info_array": [
                        {"spirit_num": 1, "spirit_id": 1},
                        {"spirit_num": 2, "spirit_id": 2},
                        {"spirit_num": 3, "spirit_id": 3},
                        {"spirit_num": 4, "spirit_id": 4},
                    ],
                    "venus_chara_command_info_array": [
                        {"command_id": 101, "spirit_id": 9},  # Blue single -> Red still leads 4-1!
                        {"command_id": 103, "spirit_id": 3},  # Red
                    ],
                },
            }
            sweepy_spd45 = Advice(category="training", headline="TRAIN SPEED", highlight_facility="speed", action={"kind": "training", "facility": "speed"})
            out_45, _ = sb.review(sweepy_spd45, {}, state_t45_maj, mdb)
            self.assertEqual(out_45.highlight_facility, "speed")
            sb.close()
        finally:
            tmpdir.cleanup()

    def test_second_brain_agy_stream_and_reflection_log(self) -> None:
        from advisor.second_brain import SecondBrain

        mdb = MasterDB()
        tmpdir = tempfile.TemporaryDirectory()
        try:
            log_dir = Path(tmpdir.name) / "sb_logs"
            sb = SecondBrain(mode="agy", model="gemini-4-hydrogen", agy_binary="fake-agy", log_dir=log_dir)
            self.assertTrue(sb.has_llm_ready())
            self.assertIn("gemini-4-hydrogen-low", sb.llm_backend_label())

            # Inject a mock _AgyStreamSession to test:
            #   Turn 15: Blind AGY picks Speed -> matches Sweepy (Blind Consensus, NO Stage-2 call!)
            #   Turn 16: Blind AGY picks Wit -> conflicts with Sweepy's Power -> Stage-2 resolves winner="second_brain"!
            #   Turn 17: Blind AGY picks Rest -> conflicts with Sweepy's Speed -> Stage-2 resolves winner="sweepy"!
            prompts_seen: list[str] = []
            canned = [
                # T15 Stage 1 (blind pick = speed -> agrees with Sweepy)
                {
                    "status": "SUCCESS",
                    "response": json.dumps({
                        "action_type": "training",
                        "facility": "speed",
                        "choice_slot": None,
                        "confidence": "high",
                        "reason": "Strong early Speed gain.",
                    }),
                    "usage": {"input_tokens": 500, "output_tokens": 40, "cache_read_tokens": 0},
                },
                # T16 Stage 1 (blind pick = wiz -> conflicts with Sweepy's power)
                {
                    "status": "SUCCESS",
                    "response": "```json\n" + json.dumps({
                        "action_type": "training",
                        "facility": "wiz",
                        "choice_slot": None,
                        "confidence": "high",
                        "reason": "Wit recovers energy and stacks Blue shards.",
                    }) + "\n```",
                    "usage": {"input_tokens": 600, "output_tokens": 50, "cache_read_tokens": 450},
                },
                # T16 Stage 2 (conflict resolution -> AGY wins!)
                {
                    "status": "SUCCESS",
                    "response": json.dumps({
                        "winner": "second_brain",
                        "reason": "Energy recovery + Blue shard beats raw Power here.",
                    }),
                    "usage": {"input_tokens": 700, "output_tokens": 35, "cache_read_tokens": 600},
                },
                # T17 Stage 1 (blind pick = rest -> conflicts with Sweepy's speed)
                {
                    "status": "SUCCESS",
                    "response": json.dumps({
                        "action_type": "rest",
                        "facility": None,
                        "choice_slot": None,
                        "confidence": "medium",
                        "reason": "Low energy; rest safely.",
                    }),
                    "usage": {"input_tokens": 750, "output_tokens": 35, "cache_read_tokens": 650},
                },
                # T17 Stage 2 (conflict resolution -> yields to Sweepy!)
                {
                    "status": "SUCCESS",
                    "response": json.dumps({
                        "winner": "sweepy",
                        "reason": "Speed rainbow at 0% fail beats resting.",
                    }),
                    "usage": {"input_tokens": 800, "output_tokens": 35, "cache_read_tokens": 700},
                },
            ]

            class _FakeSession:
                model = "gemini-4-hydrogen-low"

                def ask(self, first_p: str, follow_p: str, *, cancel_event=None):
                    prompts_seen.append(first_p if not prompts_seen else follow_p)
                    return canned.pop(0), ""

                def close(self) -> None:
                    pass

            sb._agy_session = _FakeSession()  # type: ignore[assignment]

            state_t15 = {
                "chara_info": {"scenario_id": 5, "turn": 15, "vital": 70, "max_vital": 100, "speed": 420},
                "home_info": {"command_info_array": []},
                "venus_data_set": {"venus_chara_info_array": [], "spirit_info_array": []},
            }
            sw1 = Advice(category="training", headline="TRAIN SPEED", highlight_facility="speed", action={"kind": "training", "facility": "speed"})
            out1, note1 = sb.review(sw1, {}, state_t15, mdb)
            self.assertEqual(out1.headline, "TRAIN SPEED")
            self.assertIn("Strong early Speed gain.", out1.subline)
            self.assertIn("BLIND CONSENSUS", note1)
            # Confirm Stage 1 prompt did NOT leak Sweepy's pick!
            self.assertNotIn("sweepy_pick", prompts_seen[0])

            state_t16 = {
                "chara_info": {"scenario_id": 5, "turn": 16, "vital": 48, "max_vital": 100, "speed": 448},
                "home_info": {"command_info_array": []},
                "venus_data_set": {"venus_chara_info_array": [], "spirit_info_array": []},
            }
            sw2 = Advice(category="training", headline="TRAIN POWER", highlight_facility="power", action={"kind": "training", "facility": "power"})
            previews: list[Advice] = []
            ind2 = sb.decide_independent(state_t16, mdb)
            out2, note2 = sb.reconcile(sw2, {}, ind2, state_t16, mdb, on_conflict_preview=previews.append)
            self.assertEqual(len(previews), 1)
            self.assertEqual(previews[0].category, "searching")
            self.assertEqual(out2.category, "disagree")
            self.assertEqual(out2.highlight_facility, "wiz")
            self.assertIn("TRAIN WIT", out2.headline)
            self.assertIn("WON CONFLICT", note2)

            # Verify outing override propagates is_pal_outing=True when Ancestors (30137) is in deck at turn >= 13
            from advisor.second_brain import _make_override_advice
            state_anc = {
                "chara_info": {
                    "scenario_id": 5,
                    "turn": 16,
                    "vital": 48,
                    "max_vital": 100,
                    "support_card_array": [{"support_card_id": 30137}],
                }
            }
            out_anc = _make_override_advice(
                sw2,
                action_type="outing",
                facility=None,
                choice_slot=None,
                reason="Pop Ancestors date",
                state=state_anc,
                event_view=None,
                source_tag="AGY",
            )
            self.assertIsNotNone(out_anc)
            self.assertTrue(out_anc.action.get("is_pal_outing"))
            self.assertEqual(out_anc.action.get("command_id"), 390)

            state_t17 = {
                "chara_info": {"scenario_id": 5, "turn": 17, "vital": 44, "max_vital": 100, "speed": 455},
                "home_info": {"command_info_array": []},
                "venus_data_set": {"venus_chara_info_array": [], "spirit_info_array": []},
            }
            sw3 = Advice(category="training", headline="TRAIN SPEED", highlight_facility="speed", action={"kind": "training", "facility": "speed"})
            out3, note3 = sb.review(sw3, {}, state_t17, mdb)
            self.assertEqual(out3.headline, "TRAIN SPEED")
            self.assertIn("Resolved -> Sweepy", out3.subline)
            self.assertIn("CONFLICT RESOLVED -> Sweepy", note3)

            # Verify JSONL reflection log recorded all 3 turns + conflict resolution cleanly
            log_files = list(log_dir.glob("run_*.jsonl"))
            self.assertEqual(len(log_files), 1)
            rows = [json.loads(ln) for ln in log_files[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["record_type"], "decision")
            self.assertEqual(rows[0]["second_brain"]["verdict"], "agree")
            self.assertNotIn("conflict_resolution", rows[0])
            self.assertEqual(rows[1]["second_brain"]["verdict"], "override")
            self.assertEqual(rows[1]["conflict_resolution"]["winner"], "second_brain")
            self.assertEqual(rows[2]["second_brain"]["verdict"], "agree")
            self.assertEqual(rows[2]["conflict_resolution"]["winner"], "sweepy")

            # Simulate actual player execution picking a 3rd option (Guts!) when Sweepy=Speed & Blind AGY=Rest -> followed_neither!
            after_t17 = {
                "chara_info": {"scenario_id": 5, "turn": 18, "vital": 53, "max_vital": 100, "speed": 485, "wiz": 330, "skill_point": 200},
                "venus_data_set": {"venus_chara_info_array": [{"chara_id": 9040, "venus_level": 2}], "venus_spirit_active_effect_info_array": [{"chara_id": 9040}], "spirit_info_array": []},
            }
            sb.record_execution({"kind": "training", "command_id": 103, "facility": "guts"}, after_t17, result_state=0)
            sb.record_race_result(turn=48, program_id=163, race_name="Arima Kinen", result_rank=1, state=after_t17, target_rank=1, mandatory=True)
            sb.record_run_summary(after_t17, mdb, completed=True)

            rows_all = [json.loads(ln) for ln in log_files[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
            types = [r["record_type"] for r in rows_all]
            self.assertEqual(types, ["decision", "decision", "decision", "execution", "race_result", "run_summary"])
            exec_row = rows_all[3]
            self.assertEqual(exec_row["compliance"], "followed_neither")
            self.assertTrue(exec_row["followed_neither"])
            self.assertEqual(exec_row["neither_detail"]["actual_label"], "TRAIN GUTS")
            race_row = rows_all[4]
            self.assertTrue(race_row["red_active"])
            summary_row = rows_all[5]
            self.assertEqual(summary_row["decisions"]["independent_conflicts"], 2)
            self.assertEqual(summary_row["decisions"]["conflicts_won_by_sb"], 1)
            self.assertEqual(summary_row["decisions"]["conflicts_won_by_sweepy"], 1)
            self.assertEqual(summary_row["compliance"]["followed_neither"], 1)
            self.assertEqual(summary_row["anchor_red_hits"]["T48"], True)
            self.assertEqual(summary_row["races"]["wins"], 1)
            self.assertIn("sweepy_training", summary_row["tag_stats"])

            # Verify venus_race mandatory guard, evolve skip, T77 HARD HOLD Wit > Rest, and Slot 8 trailing Red guard
            sb_smart = SecondBrain(mode="agy_smart", agy_binary="fake-agy", log_dir=log_dir)
            gm_race_adv = Advice(category="race", headline="ENTER GRAND MASTERS RACE", action={"kind": "venus_race"})
            bad_ind = {"source": "agy_smart", "action": {"kind": "training", "facility": "power", "command_id": 102}, "label": "TRAIN POWER", "reason": "bad", "latency_ms": 10}
            out_gm, _ = sb_smart.reconcile(gm_race_adv, {}, bad_ind, after_t17, mdb)
            self.assertEqual(out_gm.category, "race")
            self.assertTrue(sb_smart.should_postcheck_sweepy(Advice(category="race", headline="ENTER RACE: G3", action={"kind": "race", "mandatory": False}), after_t17))
            self.assertFalse(sb_smart.should_postcheck_sweepy(gm_race_adv, after_t17))

            # Evolve screen must be skipped without overriding
            ev_adv = Advice(category="evolve", headline="CONFIRM SKILL EVOLUTION", action={})
            out_ev, note_ev = sb_smart.reconcile(ev_adv, {}, bad_ind, after_t17, mdb)
            self.assertEqual(out_ev.category, "evolve")
            self.assertEqual(note_ev, "")

            # T77 HARD HOLD at low energy (27/104): must pick Wit (10% fail) instead of REST!
            state_t77 = {
                "chara_info": {"scenario_id": 5, "turn": 77, "vital": 27, "max_vital": 104},
                "home_info": {
                    "command_info_array": [
                        {"command_id": 101, "failure_rate": 49, "params_inc_dec_info_array": [{"target_type": 1, "value": 16}]},
                        {"command_id": 106, "failure_rate": 10, "params_inc_dec_info_array": [{"target_type": 5, "value": 23}, {"target_type": 30, "value": 8}]},
                    ]
                },
                "venus_data_set": {
                    "venus_chara_info_array": [{"chara_id": 9040, "venus_level": 3}],
                    "venus_spirit_active_effect_info_array": [],
                    "spirit_info_array": [{"spirit_num": 15, "spirit_id": 9040}],
                },
            }
            sw_pop77 = Advice(category="wisdom", headline="ACTIVATE GODDESS WISDOM", action={"kind": "wisdom"})
            out_77, _ = sb_smart.reconcile(sw_pop77, {}, None, state_t77, mdb)
            self.assertEqual(out_77.category, "training")
            self.assertEqual(out_77.highlight_facility, "wiz")

            # T66 Slot 8 (7/8) when Red trails Blue 2-3: Rule 4 must NOT force Power over stronger Guts just for a 50/50 tie!
            state_t66 = {
                "chara_info": {"scenario_id": 5, "turn": 66, "vital": 99, "max_vital": 104},
                "home_info": {
                    "command_info_array": [
                        {"command_id": 103, "failure_rate": 0, "params_inc_dec_info_array": [{"target_type": 4, "value": 43}, {"target_type": 30, "value": 14}]},
                        {"command_id": 102, "failure_rate": 0, "params_inc_dec_info_array": [{"target_type": 3, "value": 32}, {"target_type": 30, "value": 8}]},
                    ]
                },
                "venus_data_set": {
                    "venus_chara_info_array": [{"chara_id": 9040, "venus_level": 3}],
                    "venus_spirit_active_effect_info_array": [],
                    "spirit_info_array": [
                        {"spirit_num": 1, "spirit_id": 1},
                        {"spirit_num": 2, "spirit_id": 2},
                        {"spirit_num": 3, "spirit_id": 17},
                        {"spirit_num": 4, "spirit_id": 9},
                        {"spirit_num": 5, "spirit_id": 10},
                        {"spirit_num": 6, "spirit_id": 11},
                        {"spirit_num": 7, "spirit_id": 18},
                    ],
                    "venus_chara_command_info_array": [
                        {"command_id": 103, "spirit_id": 9},   # Blue
                        {"command_id": 102, "spirit_id": 3},   # Red
                    ],
                },
            }
            sw_gut66 = Advice(category="training", headline="TRAIN GUTS", highlight_facility="guts", action={"kind": "training", "facility": "guts"})
            out_66, _ = sb_smart.reconcile(sw_gut66, {}, None, state_t66, mdb)
            self.assertEqual(out_66.highlight_facility, "guts")

            sb_smart.close()
            sb.close()
        finally:
            tmpdir.cleanup()


if __name__ == "__main__":
    unittest.main()
