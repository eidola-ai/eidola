#!/usr/bin/env python3
"""Summarize Qwen4 DeltaNet intervals in a read-only Nsight Systems SQLite export.

Run with python3 -I and the export as the sole argument. Programmatic dependent
launch allows a kernel to start on its predecessor's stream before that predecessor
finishes. Its interval includes the dependency wait. Report both that overlap and
the time it adds to the stream's completion frontier; neither is an instruction
timer, and overlapping kernel intervals must not be summed as layer latency.
"""

import argparse
import collections
import json
import pathlib
import sqlite3
import statistics


def summarize(path):
    uri = pathlib.Path(path).resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        rows = db.execute(
            """
            SELECT k.start, k.end, s.value, k.gridX, k.gridY,
                   k.globalPid, k.deviceId, k.contextId, k.streamId, k.correlationId
            FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
            JOIN StringIds AS s ON s.id = k.shortName
            ORDER BY k.start, k.end, k.correlationId
            """
        ).fetchall()

    streams = collections.defaultdict(list)
    for row in rows:
        streams[row[5:9]].append(row)
    groups = collections.defaultdict(list)
    for stream in streams.values():
        frontier = 0
        for i, row in enumerate(stream):
            start, end, name, gx, gy = row[:5]
            if name.startswith("eidola_qwen4_dn_") and "widen" not in name:
                previous = stream[i - 1][2] if i else ""
                following = stream[i + 1][2] if i + 1 < len(stream) else ""
                recurrence = (
                    following if "_dn_in_" in name
                    else previous if "_dn_out_" in name
                    else name
                )
                if recurrence == "eidola_qwen4_dn_rec":
                    phase = "general"
                elif recurrence == "eidola_qwen4_dn_rec_short":
                    phase = "short"
                else:
                    phase = "unpaired"
                elapsed = (end - start) / 1000
                overlap = max(0, min(end, frontier) - start) / 1000
                completion = max(0, end - max(start, frontier)) / 1000
                groups[(name, phase, gx, gy)].append((elapsed, overlap, completion))
            frontier = max(frontier, end)

    for (name, phase, gx, gy), samples in sorted(groups.items()):
        means = [statistics.mean(column) for column in zip(*samples)]
        print(json.dumps({
            "kernel": name,
            "recurrence": phase,
            "grid": [gx, gy],
            "launches": len(samples),
            "interval_us": round(means[0], 3),
            "same_stream_overlap_us": round(means[1], 3),
            "completion_us": round(means[2], 3),
            "median_completion_us": round(statistics.median(s[2] for s in samples), 3),
        }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", help="Nsight Systems SQLite export")
    summarize(parser.parse_args().export)
