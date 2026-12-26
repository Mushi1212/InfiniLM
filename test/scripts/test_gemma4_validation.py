"""Exercise the offline validation tools without a model or a GPU."""

import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "gemma4_validation", ROOT / "scripts/gemma4_validation.py"
)
validation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validation)


class TokenComparisonTest(unittest.TestCase):
    def test_archived_vision_pairs(self):
        path = ROOT / "比赛文档/推理赛道/自行测评数据/C550_E2B_VISION_20261211.jsonl"
        with redirect_stdout(io.StringIO()) as output:
            status = validation.main(["tokens", str(path), "--expected-count", "3"])
        self.assertEqual(status, 1)
        summary = json.loads(output.getvalue())
        self.assertEqual(summary["matched"], 2)
        diff = summary["differences"]["image-003"]
        self.assertEqual(diff["first_different_token"], 67)
        self.assertEqual((diff["expected_id"], diff["actual_id"]), (27151, 112508))

    def test_identical_sequences(self):
        row = {"expected_ids": [4, 5], "output_ids": [4, 5]}
        self.assertEqual(validation.compare_tokens({"a": row})["matched"], 1)

    def test_first_difference_is_one_based_and_counts_early_stops(self):
        for actual, position, expected_id, actual_id in [
            ([9, 2], 1, 1, 9),
            ([1, 9], 2, 2, 9),
            ([], 1, 1, None),
            ([1], 2, 2, None),
            ([1, 2, 3], 3, None, 3),
        ]:
            with self.subTest(actual=actual):
                result = validation.compare_tokens(
                    {"a": {"expected_ids": [1, 2], "output_ids": actual}}
                )
                diff = result["differences"]["a"]
                self.assertEqual(diff["first_different_token"], position)
                self.assertEqual(diff["expected_id"], expected_id)
                self.assertEqual(diff["actual_id"], actual_id)

    def test_invalid_tokens(self):
        for ids in ([], [-1], [True], [2.0], "1"):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                validation.compare_tokens(
                    {"a": {"expected_ids": ids, "output_ids": [1]}}
                )

    def test_cli_distinguishes_mismatch_from_invalid_records(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "pairs.jsonl"
            row = '{"case":"a","expected_ids":[1],"output_ids":[2]}\n'
            args = ["tokens", str(file), "--expected-count", "1"]
            file.write_text(row, encoding="utf-8")
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(validation.main(args), 1)
            self.assertEqual(json.loads(output.getvalue())["matched"], 0)
            for content in ("", "{", row + row, row + row.replace('"a"', '"b"')):
                file.write_text(content, encoding="utf-8")
                with (
                    self.subTest(content=content),
                    redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as exc,
                ):
                    validation.main(args)
                self.assertEqual(exc.exception.code, 2)


class ResponseComparisonTest(unittest.TestCase):
    def setUp(self):
        self.reference = {
            "a": {"text": "四"},
            "b": {"response": "OK", "prompt": "test"},
        }
        self.data = {
            "model": "test",
            "total": 2,
            "results": [
                {"id": "b", "output": "OK\n", "prompt": "test", "passed": True},
                {"id": "a", "output": "四", "passed": False},
            ],
        }

    def test_match_by_id_and_separate_substring_score(self):
        summary = validation.compare_responses(self.reference, self.data)
        self.assertEqual(summary["matched"], 2)
        self.assertEqual(summary["substring_matched"], 1)

    def test_failed_request_and_decoded_mismatch(self):
        self.data["results"][0]["error"] = "timeout"
        self.data["results"][1]["output"] = "4"
        summary = validation.compare_responses(self.reference, self.data)
        self.assertEqual(summary["errors"], ["b"])
        self.assertEqual(summary["different"], ["a"])
        self.assertEqual(summary["matched"], 0)

    def test_empty_output_is_an_error(self):
        self.data["results"][0]["output"] = " "
        self.assertEqual(
            validation.compare_responses(self.reference, self.data)["errors"], ["b"]
        )

    def test_reject_mixed_cases_or_prompts(self):
        item = self.data["results"][0]
        for update in ({"id": "a"}, {"id": "other"}, {"prompt": "wrong"}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.data["results"][0] = {**item, **update}
                validation.compare_responses(self.reference, self.data)


class BenchmarkTest(unittest.TestCase):
    def setUp(self):
        self.data = {
            "model": "test",
            "modality": "text",
            "asset_id": "text-fixed",
            "input_len_tokens": 2048,
            "warmup_runs": 1,
            "measured_runs": 3,
            "output_tokens": 128,
            "runs": [{"completion_tokens": 128, "elapsed_sec": t} for t in (4, 1, 2)],
        }

    def test_recompute_medians_and_convert_to_ms(self):
        samples = [
            {
                "first_streamed_content_seconds": t,
                "prefill_step_and_sampling_seconds": t / 2,
            }
            for t in (0.3, 0.1, 0.2)
        ]
        result = validation.summarize_benchmark(self.data, {"text": {"runs": samples}})
        self.assertEqual(result["median_throughput_tok_s"], 64)
        self.assertEqual(result["median_first_streamed_content_ms"], 200)
        self.assertEqual(result["median_prefill_step_and_sampling_ms"], 100)

    def test_fixed_protocol(self):
        for key, value in [
            ("input_len_tokens", 1024),
            ("asset_id", "image-001"),
            ("warmup_runs", 0),
            ("measured_runs", 2),
            ("runs", self.data["runs"][:2]),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validation.summarize_benchmark({**self.data, key: value})

    def test_invalid_samples(self):
        for key, value in [
            ("elapsed_sec", 0),
            ("elapsed_sec", float("nan")),
            ("completion_tokens", 127),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                data = {
                    **self.data,
                    "runs": [
                        {**self.data["runs"][0], key: value},
                        *self.data["runs"][1:],
                    ],
                }
                validation.summarize_benchmark(data)

    def test_memory_peak(self):
        with tempfile.TemporaryDirectory() as folder:
            bench = Path(folder) / "bench.json"
            memory = Path(folder) / "memory.txt"
            bench.write_text(json.dumps(self.data), encoding="utf-8")
            memory.write_text("0\n1024\n999\n", encoding="utf-8")
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(
                    validation.main(["benchmark", str(bench), "--memory", str(memory)]),
                    0,
                )
            self.assertEqual(
                json.loads(output.getvalue())["sampled_peak_memory_mib"], 1024
            )

    def test_device_counters_require_activity(self):
        row = {
            "generated_tokens": 3,
            "kernel_launches": 10,
            "device_to_host": {"calls": 3, "bytes": 24, "largest_bytes": 8},
        }
        data = {"coverage": ["mcLaunchKernel", "mcMemcpy"], "cases": {"a": row}}
        self.assertEqual(
            validation.summarize_device_samples(data)["cases"]["a"]["d2h_bytes"], 24
        )
        row["kernel_launches"] = 0
        with self.assertRaises(ValueError):
            validation.summarize_device_samples(data)
