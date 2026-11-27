"""14P.2a. Deterministic picture of the frozen frame task pool.

Not the trainer. The same inputs always produce the same completion order.
Environment identity is not a value the schedule writes.
"""
import unittest


def buffer_of(env_id, n_envs, n_buffers):
    if n_envs % n_buffers != 0:
        raise ValueError("env count must divide across buffers")
    return env_id // (n_envs // n_buffers)


def searches(env_id, n_envs, share):
    """fice_frozen_search_in_share: the first share of the env ids."""
    if not (0.0 < share <= 1.0):
        return False
    if share == 1.0:
        return True
    return env_id < int(share * n_envs)


def search_counts(n_envs, n_buffers, share):
    counts = [0] * n_buffers
    for env_id in range(n_envs):
        if searches(env_id, n_envs, share):
            counts[buffer_of(env_id, n_envs, n_buffers)] += 1
    return counts


def identities(n_envs, n_buffers, share):
    """Fields the pool is not allowed to move. Seat is j % 2 inside a buffer
    when every env is hist and the buffer starts on an even id, which is the
    4096 / 4 geometry."""
    per = n_envs // n_buffers
    rows = []
    for env_id in range(n_envs):
        buf = env_id // per
        local = env_id - buf * per
        rows.append({
            "env_id": env_id,
            "buffer": buf,
            "searches": searches(env_id, n_envs, share),
            "seat": local % 2,
            "rng_env": env_id,
        })
    return rows


def _costs(n_envs, n_buffers, share, search_cost, plain_cost):
    return [
        search_cost if searches(env_id, n_envs, share) else plain_cost
        for env_id in range(n_envs)
    ]


def _finish(completions, n_envs):
    owners = {}
    for row in completions:
        key = (row["env_id"], row["frame"])
        if key in owners:
            raise AssertionError(f"two owners for {key}")
        owners[key] = row["worker"]
    return owners


def simulate(n_envs, n_buffers, share, n_workers, search_cost, plain_cost,
             frames=1, cancel_after=None, identity=None):
    """Frozen pool. One FIFO queue. Lowest free worker id takes the oldest task.

    Frame 0 of every buffer is ready together. A buffer's next frame is
    queued only after its own upload. cancel_after is a claim count: claimed
    steps finish, and anything still queued is dropped.
    """
    if n_workers < 1:
        raise ValueError("need a worker")
    per = n_envs // n_buffers
    cost = _costs(n_envs, n_buffers, share, search_cost, plain_cost)
    queue = [(env_id, 0) for env_id in range(n_envs)]
    idle = list(range(n_workers))
    in_flight = []  # (worker, env_id, frame, start, end)
    completions = []
    uploads = []
    dropped = []
    peak_queue = 0
    claims = 0
    cancelled = False
    published = [1] * n_buffers  # frame 0 is already queued
    now = 0
    guard = n_envs * frames + 2

    while guard > 0:
        guard -= 1
        peak_queue = max(peak_queue, len(queue))
        if len(queue) + len(in_flight) > n_envs:
            raise AssertionError("more than one outstanding task per environment")
        # At most one outstanding task per environment.
        outstanding = [env_id for env_id, _frame in queue]
        outstanding += [env_id for _w, env_id, _f, _s, _e in in_flight]
        if len(outstanding) != len(set(outstanding)):
            raise AssertionError("two tasks for one environment")

        idle.sort()
        while idle and queue and not cancelled:
            worker = idle.pop(0)
            env_id, frame = queue.pop(0)
            in_flight.append((worker, env_id, frame, now, now + cost[env_id]))
            claims += 1
            if cancel_after is not None and claims >= cancel_after:
                cancelled = True
                dropped.extend(env_id for env_id, _frame in queue)
                queue.clear()

        if not in_flight:
            break

        now = min(end for *_rest, end in in_flight)
        finished = [item for item in in_flight if item[4] == now]
        in_flight = [item for item in in_flight if item[4] != now]
        finished.sort(key=lambda item: (item[1], item[0]))
        touched = set()
        for worker, env_id, frame, start, end in finished:
            idle.append(worker)
            buf = buffer_of(env_id, n_envs, n_buffers)
            row = {
                "env_id": env_id, "frame": frame, "worker": worker,
                "start": start, "end": end, "buffer": buf,
            }
            if identity is not None:
                src = identity[env_id]
                row["searches"] = src["searches"]
                row["seat"] = src["seat"]
                row["rng_env"] = src["rng_env"]
            completions.append(row)
            touched.add((buf, frame))
        for buf, frame in sorted(touched):
            ended = [row for row in completions
                     if row["buffer"] == buf and row["frame"] == frame]
            if len(ended) != per:
                continue
            upload = max(row["end"] for row in ended)
            uploads.append({"buffer": buf, "frame": frame, "time": upload})
            nxt = frame + 1
            if nxt < frames and not cancelled and published[buf] == nxt:
                queue.extend((env_id, nxt) for env_id in range(buf * per, (buf + 1) * per))
                published[buf] = nxt + 1
        if cancelled and not in_flight:
            break
    else:
        raise AssertionError("schedule did not finish")

    return {
        "completions": completions,
        "uploads": uploads,
        "dropped": dropped,
        "peak_queue": peak_queue,
        "makespan": max((row["end"] for row in completions), default=0),
        "owners": _finish(completions, n_envs),
    }


def simulate_private(n_envs, n_buffers, share, n_workers, search_cost, plain_cost):
    """Today's teams. Workers are split across buffers and never cross."""
    if n_workers < n_buffers or n_workers % n_buffers != 0:
        raise ValueError("private teams need a whole number of workers per buffer")
    per = n_envs // n_buffers
    width = n_workers // n_buffers
    cost = _costs(n_envs, n_buffers, share, search_cost, plain_cost)
    completions = []
    for buf in range(n_buffers):
        ids = list(range(buf * per, (buf + 1) * per))
        # Static-style chunks: worker k inside the team takes a contiguous slice.
        # Equal env counts divide evenly across the team's workers.
        if per % width != 0:
            raise ValueError("env count must divide across the team")
        chunk = per // width
        for k in range(width):
            worker = buf * width + k
            t = 0
            for env_id in ids[k * chunk:(k + 1) * chunk]:
                completions.append({
                    "env_id": env_id, "frame": 0, "worker": worker,
                    "start": t, "end": t + cost[env_id], "buffer": buf,
                })
                t += cost[env_id]
    completions.sort(key=lambda row: (row["end"], row["env_id"], row["worker"]))
    return {
        "completions": completions,
        "makespan": max(row["end"] for row in completions),
        "owners": _finish(completions, n_envs),
    }


def owners_wait_without_pulling(n_envs, n_buffers):
    """Each owner blocks on its own counter and does not dequeue.

    The queue stays full, so the counters stay at 0 and the schedule does
    not finish. Returns False.
    """
    per = n_envs // n_buffers
    queue = list(range(n_envs))
    counters = [0] * n_buffers
    for _ in range(n_envs):
        # Waiting is not a claim. Nothing else is pulling.
        if not queue:
            break
    return all(counter == per for counter in counters)


class ScheduleDesignTest(unittest.TestCase):
    def test_half_search_counts_match_the_ticket(self):
        self.assertEqual(search_counts(4096, 4, 0.5), [1024, 1024, 0, 0])

    def test_global_pool_beats_private_teams(self):
        # 4 envs, 2 buffers, share 0.5. Two search steps cost 10, two plain
        # steps cost 1. One worker per buffer takes 20. Two shared workers
        # take 11.
        local = simulate_private(4, 2, 0.5, 2, 10, 1)
        shared = simulate(4, 2, 0.5, 2, 10, 1)
        self.assertEqual(local["makespan"], 20)
        self.assertEqual(shared["makespan"], 11)
        self.assertLess(shared["makespan"], local["makespan"])

    def test_completion_order_is_deterministic_and_identity_is_fixed(self):
        before = identities(8, 4, 0.5)
        snapshot = [dict(row) for row in before]
        first = simulate(8, 4, 0.5, 4, 5, 1, frames=2, identity=before)
        second = simulate(8, 4, 0.5, 4, 5, 1, frames=2, identity=before)
        self.assertEqual(before, snapshot)
        self.assertEqual(first["completions"], second["completions"])
        self.assertEqual(first["uploads"], second["uploads"])
        seen = {(row["env_id"], row["frame"]) for row in first["completions"]}
        self.assertEqual(seen, {(env_id, frame) for env_id in range(8) for frame in range(2)})
        for row in first["completions"]:
            src = snapshot[row["env_id"]]
            self.assertEqual(row["buffer"], src["buffer"])
            self.assertEqual(row["searches"], src["searches"])
            self.assertEqual(row["seat"], src["seat"])
            self.assertEqual(row["rng_env"], src["rng_env"])

    def test_upload_waits_for_the_buffer_and_the_next_frame_waits_for_upload(self):
        run = simulate(8, 4, 0.5, 4, 5, 1, frames=2)
        for upload in run["uploads"]:
            rows = [row for row in run["completions"]
                    if row["buffer"] == upload["buffer"] and row["frame"] == upload["frame"]]
            self.assertEqual(len(rows), 2)
            self.assertEqual(upload["time"], max(row["end"] for row in rows))
        by_upload = {(item["buffer"], item["frame"]): item["time"] for item in run["uploads"]}
        for row in run["completions"]:
            if row["frame"] == 0:
                continue
            self.assertGreaterEqual(
                row["start"], by_upload[(row["buffer"], row["frame"] - 1)])

    def test_cancel_finishes_claimed_work_and_drops_the_rest(self):
        run = simulate(8, 4, 0.5, 2, 5, 1, cancel_after=2)
        done = {row["env_id"] for row in run["completions"]}
        dropped = set(run["dropped"])
        self.assertEqual(len(done), 2)
        self.assertEqual(done & dropped, set())
        self.assertEqual(done | dropped, set(range(8)))
        self.assertLessEqual(run["peak_queue"], 8)

    def test_waiting_without_pulling_does_not_finish(self):
        self.assertFalse(owners_wait_without_pulling(4, 2))
        finished = simulate(4, 2, 0.5, 2, 3, 1)
        self.assertEqual(len(finished["owners"]), 4)

    def test_reference_geometry_stays_inside_the_queue_bound(self):
        run = simulate(4096, 4, 0.5, 8, 4, 1)
        self.assertEqual(len(run["completions"]), 4096)
        self.assertEqual(len({row["env_id"] for row in run["completions"]}), 4096)
        self.assertLessEqual(run["peak_queue"], 4096)
        local = simulate_private(4096, 4, 0.5, 8, 4, 1)
        self.assertLess(run["makespan"], local["makespan"])


if __name__ == "__main__":
    unittest.main()
