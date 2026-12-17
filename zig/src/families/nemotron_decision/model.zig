//! One bidirectional pass over packed decision reads: groups of a trunk (attending to itself) and branches over it.
const std = @import("std");
const cuda = @import("cuda");
const Config = @import("config.zig").Config;
const Weights = @import("weights.zig").Weights;
const kern = @import("kernels.zig");
const rope = @import("rope.zig");
const Linear = cuda.cublaslt.Linear;
const Allocator = std.mem.Allocator;

const workspace_bytes = 32 << 20;
/// FFN rows a step: gate|up for this many rows at once bounds the widest scratch.
pub const ffn_rows = 8192;
pub const readouts_most = 4096;
pub const candidates_most = 8192;
const plans_most = 512;

/// A trunk every branch of the group reads (empty: each branch is a read of its own), and its branches.
pub const Group = struct { trunk: []const u32, branches: []const []const u32 };

pub const Model = struct {
    gpa: Allocator,
    cfg: *const Config,
    w: *const Weights,
    k: kern.Kernels,
    embed: cuda.embed_rows.EmbedRows,
    lt: cuda.cublaslt.Library,
    stream: cuda.Stream,
    rows_most: usize,
    scratch: cuda.DeviceBuffer,
    tables: cuda.DeviceBuffer, // cos, sin [rows_most, dim] and the query scale [rows_most], bf16
    workspace: cuda.DeviceBuffer,
    host: cuda.HostBuffer, // pinned: the pass's index rows in, the candidate logits out
    linears: std.AutoHashMapUnmanaged([3]u64, Linear) = .empty,
    b: Buffers,
    cos: u64,
    sin: u64,
    qscale: u64,

    const Buffers = struct { index: u64, h: u64, x: u64, qkv: u64, q: u64, kk: u64, v: u64, y: u64, gu: u64, g: u64, xr: u64, logits: u64 };

    /// Scratch for passes of up to `rows_most` rows (a read's longest).
    pub fn init(gpa: Allocator, d: *const cuda.Driver, cfg: *const Config, w: *const Weights, rows_most: usize) !Model {
        var m: Model = .{ .gpa = gpa, .cfg = cfg, .w = w, .rows_most = rows_most, .k = try kern.Kernels.load(d), .embed = undefined, .lt = undefined, .stream = undefined, .scratch = undefined, .tables = undefined, .workspace = undefined, .host = undefined, .b = undefined, .cos = 0, .sin = 0, .qscale = 0 };
        errdefer m.k.unload();
        m.embed = try cuda.embed_rows.EmbedRows.load(d);
        errdefer m.embed.unload();
        m.lt = try cuda.cublaslt.Library.open();
        errdefer m.lt.close();
        m.stream = try cuda.Stream.init(d, true);
        errdefer m.stream.deinit();
        const r = rows_most;
        const h = cfg.hidden;
        const c: usize = @min(r, ffn_rows);
        const sizes = [_]usize{ indexBytes(r), 2 * r * h, 2 * r * h, 2 * r * cfg.qkv(), 2 * r * cfg.heads * cfg.dim, 2 * r * cfg.kv_heads * cfg.dim, 2 * r * cfg.kv_heads * cfg.dim, 2 * r * h, 2 * c * 2 * cfg.ffn, 2 * c * cfg.ffn, 2 * readouts_most * h, 4 * candidates_most };
        var at: [sizes.len]u64 = undefined;
        m.scratch = try alloc(d, &sizes, &at);
        errdefer m.scratch.free();
        m.b = .{ .index = at[0], .h = at[1], .x = at[2], .qkv = at[3], .q = at[4], .kk = at[5], .v = at[6], .y = at[7], .gu = at[8], .g = at[9], .xr = at[10], .logits = at[11] };
        m.workspace = try cuda.DeviceBuffer.alloc(d, workspace_bytes);
        errdefer m.workspace.free();
        m.host = try cuda.HostBuffer.alloc(d, indexBytes(r) + 4 * candidates_most);
        errdefer m.host.free();
        try m.buildTables(d, r);
        return m;
    }

    fn buildTables(m: *Model, d: *const cuda.Driver, r: usize) !void {
        const dim = m.cfg.dim;
        var inv: [64]f32 = undefined;
        rope.invFreq(m.cfg.rope, dim, inv[0 .. dim / 2]);
        m.tables = try cuda.DeviceBuffer.alloc(d, 2 * (2 * r * dim + r) + 4 * 64);
        m.cos = m.tables.ptr;
        m.sin = m.tables.ptr + 2 * r * dim;
        m.qscale = m.tables.ptr + 4 * r * dim;
        const inv_at = 2 * (2 * r * dim + r);
        try m.tables.upload(inv_at, std.mem.sliceAsBytes(inv[0 .. dim / 2]));
        const rp = m.cfg.rope;
        try m.k.ropeTable(m.stream, m.tables.ptr + inv_at, m.cos, m.sin, m.qscale, r, dim / 2, @floatCast(rope.attentionFactor(rp)), @floatCast(rp.llama4_beta), @floatFromInt(rp.original_max));
        try m.stream.synchronize();
    }

    pub fn deinit(m: *Model) void {
        var it = m.linears.valueIterator();
        while (it.next()) |l| l.deinit();
        m.linears.deinit(m.gpa);
        m.host.free();
        m.workspace.free();
        m.tables.free();
        m.scratch.free();
        m.stream.deinit();
        m.lt.close();
        m.embed.unload();
        m.k.unload();
    }

    /// One pass: every branch's candidate logits (fp32 of the head's bf16) at its last row, in branch order.
    pub fn decide(m: *Model, groups: []const Group, counts: []const usize, labels: []const u32, logits: []f32) !void {
        const p = try m.upload(groups, counts, labels);
        try m.forward(p);
        const out = m.host.slice(f32)[0..labels.len];
        try m.scratch.downloadAsync(m.b.logits - m.scratch.ptr, std.mem.sliceAsBytes(out), m.stream.handle);
        try m.stream.synchronize();
        @memcpy(logits, out);
    }

    /// What `upload` placed: the row count, segments and tiles, readouts and candidates, and their device addresses.
    const Placed = struct { rows: usize, tiles: usize, readouts: usize, cands: usize, ids: u64, pos: u64, seg: u64, tile: u64, rrows: u64, cand: u64, crow: u64 };

    fn upload(m: *Model, groups: []const Group, counts: []const usize, labels: []const u32) !Placed {
        var rows: usize = 0;
        var segs: usize = 0;
        var tiles: usize = 0;
        var readouts: usize = 0;
        const per = kern.rows_per_tile;
        for (groups) |g| {
            if (g.trunk.len > 0) {
                segs += 1;
                tiles += (g.trunk.len + per - 1) / per;
            }
            if (g.branches.len == 0) return error.EmptyGroup;
            rows += g.trunk.len;
            for (g.branches) |br| {
                if (br.len == 0) return error.EmptyBranch;
                if (g.trunk.len + br.len > m.rows_most) return error.PromptLength;
                rows += br.len;
                segs += 1;
                tiles += (br.len + per - 1) / per;
                readouts += 1;
            }
        }
        if (rows > m.rows_most) return error.PromptLength;
        if (readouts != counts.len or readouts > readouts_most or labels.len > candidates_most) return error.TooManyReadouts;
        var total: usize = 0;
        for (counts) |n| total += n;
        if (total != labels.len) return error.LabelCounts;
        const host = m.host.slice(i32);
        var off: usize = 0;
        var at: [7]usize = undefined; // each array's first word, 16-byte aligned for the int4 and int2 loads
        const ids = take(host, &off, &at[0], rows);
        const pos = take(host, &off, &at[1], rows);
        const seg = take(host, &off, &at[2], 4 * segs);
        const tile = take(host, &off, &at[3], 2 * tiles);
        const rrows = take(host, &off, &at[4], readouts);
        const cand = take(host, &off, &at[5], labels.len);
        const crow = take(host, &off, &at[6], labels.len);
        var r: usize = 0;
        var s: usize = 0;
        var t: usize = 0;
        var o: usize = 0;
        var c: usize = 0;
        for (groups) |g| {
            const t0 = r;
            if (g.trunk.len > 0) addSeg(seg, tile, &s, &t, r, g.trunk.len, r, 0);
            for (g.trunk, 0..) |id, j| {
                ids[r] = try token(id, m.cfg.vocab);
                pos[r] = @intCast(j);
                r += 1;
            }
            for (g.branches) |br| {
                addSeg(seg, tile, &s, &t, r, br.len, t0, g.trunk.len);
                for (br, 0..) |id, j| {
                    ids[r] = try token(id, m.cfg.vocab);
                    pos[r] = @intCast(g.trunk.len + j);
                    r += 1;
                }
                rrows[o] = @intCast(r - 1);
                for (0..counts[o]) |_| {
                    cand[c] = try token(labels[c], m.cfg.vocab);
                    crow[c] = @intCast(o);
                    c += 1;
                }
                o += 1;
            }
        }
        const base = m.b.index;
        try m.scratch.uploadAsync(base - m.scratch.ptr, std.mem.sliceAsBytes(host[0..off]), m.stream.handle);
        return .{ .rows = rows, .tiles = tiles, .readouts = readouts, .cands = labels.len, .ids = base + 4 * at[0], .pos = base + 4 * at[1], .seg = base + 4 * at[2], .tile = base + 4 * at[3], .rrows = base + 4 * at[4], .cand = base + 4 * at[5], .crow = base + 4 * at[6] };
    }

    /// The layers over the placed rows, then the final norm and the head at the readout rows alone.
    fn forward(m: *Model, p: Placed) !void {
        const c = m.cfg;
        const s = m.stream;
        const b = m.b;
        const h = c.hidden;
        const hd = c.heads * c.dim;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.dim)));
        const n = p.rows;
        try m.embed.bf16(s, p.ids, m.w.embed, b.h, n, h);
        for (m.w.layers, 0..) |l, i| {
            // h += the previous layer's MLP (none before the first), x = its attention norm
            try m.k.addRms(s, b.h, if (i == 0) null else b.y, l.attn_norm, b.x, null, n, h, c.eps);
            try m.linear(b.x, l.qkv, b.qkv, n, c.qkv(), h);
            try m.k.rope(s, b.qkv, p.pos, m.cos, m.sin, m.qscale, b.q, b.kk, b.v, n, c.heads, c.kv_heads);
            try m.k.attention(s, b.q, b.kk, b.v, b.x, p.seg, p.tile, p.tiles, n, c.heads, c.kv_heads, scale);
            try m.linear(b.x, l.o, b.y, n, h, hd);
            try m.k.addRms(s, b.h, b.y, l.mlp_norm, b.x, null, n, h, c.eps);
            var r: usize = 0;
            while (r < n) : (r += ffn_rows) {
                const k: usize = @min(ffn_rows, n - r);
                try m.linear(b.x + 2 * r * h, l.gate_up, b.gu, k, 2 * c.ffn, h);
                try m.k.siluMul(s, b.gu, b.g, k, c.ffn);
                try m.linear(b.g, l.down, b.y + 2 * r * h, k, h, c.ffn);
            }
        }
        try m.k.addRms(s, b.h, b.y, m.w.norm, b.xr, p.rrows, p.readouts, h, c.eps);
        try m.k.readout(s, b.xr, m.w.head, p.cand, p.crow, b.logits, p.cands, h);
    }

    /// y [rows, n] = x [rows, k] . w [n, k]^T, a cuBLASLt plan kept a shape.
    fn linear(m: *Model, x: u64, w: u64, y: u64, rows: usize, n: usize, k: usize) !void {
        const key = [3]u64{ rows, n, k };
        if (m.linears.count() >= plans_most and !m.linears.contains(key)) {
            var it = m.linears.valueIterator();
            while (it.next()) |l| l.deinit();
            m.linears.clearRetainingCapacity();
        }
        const got = try m.linears.getOrPut(m.gpa, key);
        if (!got.found_existing) got.value_ptr.* = Linear.init(&m.lt, rows, n, k, .bf16, workspace_bytes) catch |e| {
            m.linears.removeByPtr(got.key_ptr);
            return e;
        };
        try got.value_ptr.run(x, w, y, m.workspace.ptr, workspace_bytes, m.stream.handle);
    }
};

/// The pass's index rows: ids, positions, segments (4 a segment), tiles (2 each), readouts, candidates and their rows.
fn indexBytes(rows: usize) usize {
    const segs = rows; // every segment holds at least one row
    const tiles = rows;
    return 4 * (2 * rows + 4 * segs + 2 * tiles + readouts_most + 2 * candidates_most + 7 * 3);
}

fn take(host: []i32, off: *usize, first: *usize, n: usize) []i32 {
    off.* = std.mem.alignForward(usize, off.*, 4);
    first.* = off.*;
    const out = host[off.*..][0..n];
    off.* += n;
    return out;
}

fn addSeg(seg: []i32, tile: []i32, s: *usize, t: *usize, row0: usize, len: usize, trunk0: usize, trunk_len: usize) void {
    seg[4 * s.*..][0..4].* = .{ @intCast(row0), @intCast(len), @intCast(trunk0), @intCast(trunk_len) };
    var first: usize = 0;
    while (first < len) : (first += kern.rows_per_tile) {
        tile[2 * t.*..][0..2].* = .{ @intCast(s.*), @intCast(first) };
        t.* += 1;
    }
    s.* += 1;
}

/// Every token and candidate names a row of the tables: the kernels read `embed[id]` with no bound of their own.
fn token(id: u32, vocab: usize) !i32 {
    if (id >= vocab) return error.TokenOutsideVocabulary;
    return @intCast(id);
}

fn alloc(d: *const cuda.Driver, sizes: []const usize, at: []u64) !cuda.DeviceBuffer {
    var total: usize = 0;
    for (sizes) |s| total += std.mem.alignForward(usize, s, 256);
    const buf = try cuda.DeviceBuffer.alloc(d, total);
    var off: usize = 0;
    for (sizes, at) |s, *p| {
        p.* = buf.ptr + off;
        off += std.mem.alignForward(usize, s, 256);
    }
    return buf;
}

test "addSeg: a segment's rows in tiles of 32, each naming its segment and first row" {
    var seg: [8]i32 = undefined;
    var tile: [8]i32 = undefined;
    var s: usize = 0;
    var t: usize = 0;
    addSeg(&seg, &tile, &s, &t, 10, 40, 0, 10);
    try std.testing.expectEqualSlices(i32, &.{ 10, 40, 0, 10 }, seg[0..4]);
    try std.testing.expectEqual(@as(usize, 2), t);
    try std.testing.expectEqualSlices(i32, &.{ 0, 0, 0, 32 }, tile[0..4]);
}
