"""Check Gemma 4 contest outputs offline, using only the standard library."""

import argparse
import json
import math
from pathlib import Path
from statistics import median


def read_json(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in `{path}`.")
    return data


def index_cases(rows, field):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty list of cases.")
    cases = {}
    for row in rows:
        case = row.get(field) if isinstance(row, dict) else None
        if not isinstance(case, str) or not case.strip() or case in cases:
            raise ValueError(f"Invalid or duplicate case ID in `{field}`.")
        cases[case] = row
    return cases


def read_jsonl(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    return index_cases([json.loads(line) for line in lines if line.strip()], "case")


def compare_tokens(cases):
    """Locate the first differing token, including a premature end of generation."""
    differences = {}
    for case, row in cases.items():
        expected, actual = row["expected_ids"], row["output_ids"]
        for ids in (expected, actual):
            if not isinstance(ids, list) or any(
                type(token) is not int or token < 0 for token in ids
            ):
                raise ValueError(f"Invalid token IDs for `{case}`.")
        if not expected:
            raise ValueError(f"Empty token reference for `{case}`.")
        if expected == actual:
            continue
        index = next(
            (i for i, (a, b) in enumerate(zip(expected, actual)) if a != b),
            min(len(expected), len(actual)),
        )
        differences[case] = {
            "first_different_token": index + 1,
            "expected_id": expected[index] if index < len(expected) else None,
            "actual_id": actual[index] if index < len(actual) else None,
            "expected_length": len(expected),
            "actual_length": len(actual),
        }
    return {
        "total": len(cases),
        "matched": len(cases) - len(differences),
        "differences": differences,
    }


def compare_responses(reference, payload):
    """Compare decoded responses independently of the contest substring test."""
    actual = index_cases(payload["results"], "id")
    if payload["total"] != len(actual) or reference.keys() != actual.keys():
        raise ValueError(
            "Reference and result case sets must match the declared total."
        )
    errors, different = [], []
    for case, row in actual.items():
        ref = reference[case]
        if "prompt" in ref and ref["prompt"] != row["prompt"]:
            raise ValueError(f"Prompt mismatch for `{case}`.")
        expected = ref.get("response", ref.get("text"))
        if not isinstance(expected, str) or not expected.strip():
            raise ValueError(f"Missing reference response for `{case}`.")
        output = row.get("output")
        if (
            row.get("error") is not None
            or not isinstance(output, str)
            or not output.strip()
        ):
            errors.append(case)
        elif output.strip() != expected.strip():
            different.append(case)
    result = {
        "model": payload["model"],
        "total": len(actual),
        "matched": len(actual) - len(errors) - len(different),
        "errors": errors,
        "different": different,
    }
    if any("passed" in row for row in actual.values()):
        if not all(isinstance(row.get("passed"), bool) for row in actual.values()):
            raise ValueError("Incomplete substring test results.")
        result["substring_matched"] = sum(row["passed"] for row in actual.values())
    return result


def positive(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("Expected a finite positive measurement.")
    return value


def summarize_benchmark(data, timing=None):
    """Recompute medians from the three measured runs of the fixed benchmark."""
    modality = data["modality"]
    assets = {"text": "text-fixed", "image": "image-001", "audio": "audio-001"}
    if modality not in assets or data["asset_id"] != assets[modality]:
        raise ValueError("Expected the fixed benchmark input for this modality.")
    if modality == "text" and data["input_len_tokens"] != 2048:
        raise ValueError("Expected 2048 input tokens for the text benchmark.")
    runs = data["runs"]
    if (
        data["warmup_runs"] != 1
        or data["measured_runs"] != 3
        or data["output_tokens"] != 128
        or not isinstance(runs, list)
        or len(runs) != 3
        or any(run["completion_tokens"] != 128 for run in runs)
    ):
        raise ValueError("Expected one warmup and three measured runs of 128 tokens.")
    seconds = [positive(run["elapsed_sec"]) for run in runs]
    result = {
        "model": data["model"],
        "modality": modality,
        "median_elapsed_sec": median(seconds),
        "median_throughput_tok_s": median(128 / duration for duration in seconds),
    }
    if timing is not None:
        samples = timing[modality]["runs"]
        if not isinstance(samples, list) or len(samples) != 3:
            raise ValueError("Expected three separate latency measurements.")
        for key in ("first_streamed_content", "prefill_step_and_sampling"):
            result[f"median_{key}_ms"] = 1000 * median(
                positive(run[f"{key}_seconds"]) for run in samples
            )
    return result


def summarize_device_samples(data):
    """Report observed kernel launches and transfers without inferring CPU fallback."""
    cases = data["cases"]
    if not isinstance(cases, dict) or not cases:
        raise ValueError("Expected at least one device sample.")
    result = {}
    for case, row in cases.items():
        transfers = row["device_to_host"]
        counts = {
            "generated_tokens": row["generated_tokens"],
            "kernel_launches": row["kernel_launches"],
            "d2h_calls": transfers["calls"],
            "d2h_bytes": transfers["bytes"],
            "d2h_largest_bytes": transfers["largest_bytes"],
        }
        if any(type(n) is not int or n < 0 for n in counts.values()):
            raise ValueError(f"Invalid device counters for `{case}`.")
        if not counts["kernel_launches"] or not counts["generated_tokens"]:
            raise ValueError(f"No kernels or generated tokens observed for `{case}`.")
        result[case] = counts
    return {"coverage": data["coverage"], "cases": result}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    tokens = commands.add_parser("tokens", help="Compare paired token IDs in JSONL.")
    tokens.add_argument("pairs", type=Path)
    tokens.add_argument("--expected-count", type=int, help="Check the number of cases.")
    responses = commands.add_parser("responses", help="Compare decoded API outputs.")
    responses.add_argument("reference", type=Path, help="Transformers JSONL.")
    responses.add_argument("results", type=Path, help="Contest runner JSON.")
    benchmark = commands.add_parser("benchmark", help="Check one benchmark JSON file.")
    benchmark.add_argument("results", type=Path)
    benchmark.add_argument(
        "--timing", type=Path, help="Separate latency samples in JSON."
    )
    benchmark.add_argument(
        "--memory", type=Path, help="Slice usage in MiB, one integer per line."
    )
    device = commands.add_parser("device", help="Summarize recorded MACA counters.")
    device.add_argument("results", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "tokens":
            result = compare_tokens(read_jsonl(args.pairs))
            if (
                args.expected_count is not None
                and result["total"] != args.expected_count
            ):
                raise ValueError("Unexpected number of token pairs.")
        elif args.command == "responses":
            result = compare_responses(
                read_jsonl(args.reference), read_json(args.results)
            )
        elif args.command == "device":
            result = summarize_device_samples(read_json(args.results))
        else:
            timing = read_json(args.timing) if args.timing else None
            result = summarize_benchmark(read_json(args.results), timing)
            if args.memory:
                samples = [
                    int(line)
                    for line in args.memory.read_text(encoding="utf-8").splitlines()
                ]
                if not samples or min(samples) < 0:
                    raise ValueError("Invalid memory samples.")
                result["sampled_peak_memory_mib"] = max(samples)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        parser.error(f"Invalid input ({error}).")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    if args.command in ("tokens", "responses"):
        return int(result["matched"] != result["total"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
