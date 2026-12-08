"""Simple load test for the WANDS search API.

Usage: python scripts/load_test.py [--url URL] [--n N]
Sends N search requests and reports p50/p95/p99 latency.
"""

import argparse
import statistics
import time

import requests

SAMPLE_QUERIES = [
    "desk lamp",
    "modern office chair under $300",
    "rustic farmhouse dining table",
    "bathroom vanity",
    "something cozy for a small reading nook",
    "outdoor rug",
    "kitchen faucet",
    "queen bed frame",
    "industrial bookshelf",
    "cheap coffee table",
    "leather sofa",
    "nursery rocking chair",
    "standing desk",
    "wall art",
    "patio furniture set",
]


def run_load_test(base_url: str, n: int):
    latencies = []
    errors = 0

    print(f"Running {n} requests against {base_url}/search ...")
    for i in range(n):
        query = SAMPLE_QUERIES[i % len(SAMPLE_QUERIES)]
        start = time.time()
        try:
            resp = requests.get(f"{base_url}/search", params={"q": query, "k": 10}, timeout=30)
            elapsed = (time.time() - start) * 1000
            if resp.status_code == 200:
                latencies.append(elapsed)
                data = resp.json()
                n_res = data['num_results']
                print(f"  [{i + 1}/{n}] '{query}' -> {n_res} results, {elapsed:.0f}ms")
            else:
                errors += 1
                print(f"  [{i + 1}/{n}] '{query}' -> ERROR {resp.status_code}")
        except Exception as e:
            errors += 1
            print(f"  [{i + 1}/{n}] '{query}' -> EXCEPTION {e}")

    if not latencies:
        print("\nNo successful requests.")
        return

    latencies.sort()
    p50 = latencies[len(latencies) // 2]
    p95 = latencies[int(len(latencies) * 0.95)]
    p99 = latencies[int(len(latencies) * 0.99)]

    print("\n--- Load Test Results ---")
    print(f"Requests: {n} ({len(latencies)} success, {errors} errors)")
    print(f"Mean:     {statistics.mean(latencies):.0f}ms")
    print(f"p50:      {p50:.0f}ms")
    print(f"p95:      {p95:.0f}ms")
    print(f"p99:      {p99:.0f}ms")
    print(f"Min:      {min(latencies):.0f}ms")
    print(f"Max:      {max(latencies):.0f}ms")

    return {
        "total_requests": n,
        "successful": len(latencies),
        "errors": errors,
        "mean_ms": round(statistics.mean(latencies), 1),
        "p50_ms": round(p50, 1),
        "p95_ms": round(p95, 1),
        "p99_ms": round(p99, 1),
        "min_ms": round(min(latencies), 1),
        "max_ms": round(max(latencies), 1),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load test the WANDS search API")
    parser.add_argument("--url", default="http://localhost:8000", help="Base URL")
    parser.add_argument("--n", type=int, default=30, help="Number of requests")
    args = parser.parse_args()
    run_load_test(args.url, args.n)
