//! Nemotron Decision's pass queue: one pass at a time; with batching on, a pass takes every waiting read that fits.
const std = @import("std");

/// Rows a batched pass may hold when the window is shorter.
pub const rows_default = 16384;
/// Jobs one pass takes at most.
pub const jobs_most = 256;
const readouts_most = @import("nemotron_decision").model.readouts_most;
const candidates_most = @import("nemotron_decision").model.candidates_most;

/// One pass's worth of a request: a group, its readouts' counts and labels, where its logits go.
pub const Job = struct {
    group: @import("nemotron_decision").model.Group,
    counts: []const usize,
    labels: []const u32,
    out: []f32,
    rows: usize,
    done: bool = false,
    failed: bool = false,
};

pub const Queue = struct {
    io: std.Io,
    rows_most: usize, // 0: no batching, a pass is one job
    mutex: std.Io.Mutex = .init,
    changed: std.Io.Condition = .init,
    busy: bool = false,
    waiting: std.ArrayList(*Job) = .empty,

    /// Runs `jobs` to completion: this thread runs passes while none is running, taking others' waiting jobs too.
    pub fn run(q: *Queue, jobs: []Job, ctx: anytype, comptime pass: fn (@TypeOf(ctx), []const *Job) error{Failed}!void) !void {
        const gpa = std.heap.page_allocator;
        q.mutex.lockUncancelable(q.io);
        defer q.mutex.unlock(q.io);
        for (jobs) |*j| q.waiting.append(gpa, j) catch return error.Failed;
        while (true) {
            var all = true;
            for (jobs) |j| if (!j.done) {
                all = false;
            };
            if (all) break;
            if (q.busy) {
                q.changed.waitUncancelable(q.io, &q.mutex);
                continue;
            }
            var taken: [jobs_most]*Job = undefined;
            const n = q.take(&taken);
            q.busy = true;
            q.mutex.unlock(q.io);
            const ok = if (pass(ctx, taken[0..n])) true else |_| false;
            q.mutex.lockUncancelable(q.io);
            q.busy = false;
            for (taken[0..n]) |j| {
                j.done = true;
                j.failed = !ok;
            }
            q.changed.broadcast(q.io);
        }
        for (jobs) |j| if (j.failed) return error.Failed;
    }

    /// The oldest waiting jobs that fit one pass (always at least one), removed from the queue.
    fn take(q: *Queue, out: []*Job) usize {
        var n: usize = 0;
        var rows: usize = 0;
        var readouts: usize = 0;
        var cands: usize = 0;
        var i: usize = 0;
        while (i < q.waiting.items.len and n < out.len) {
            const j = q.waiting.items[i];
            const r = j.counts.len;
            const c = j.labels.len;
            const fits = n == 0 or (q.rows_most > 0 and rows + j.rows <= q.rows_most and readouts + r <= readouts_most and cands + c <= candidates_most);
            if (!fits) break;
            out[n] = j;
            n += 1;
            rows += j.rows;
            readouts += r;
            cands += c;
            i += 1;
        }
        q.waiting.replaceRangeAssumeCapacity(0, n, &.{});
        return n;
    }
};
