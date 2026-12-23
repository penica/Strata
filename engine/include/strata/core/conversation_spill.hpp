#pragma once
// include/strata/core/conversation_spill.hpp - the SSD tier of the conversation cache (phase P2 of the admission design,
// RESULTS-ENG-1116.md): where a parked conversation is written when RAM refuses it, and how much may go there.
//
// Ownership: every engine process writes into a folder of its own, `<root>/<pid>-<16 hex nonce>`, and holds a lock on
// `<that folder>/.lock` for its whole life (POSIX flock on an open file; Windows: the file opened with no sharing).  At start a
// process removes the folders under `<root>` whose lock nobody holds - and nothing else: only folders named exactly that way,
// never a link, never a file of the root, never another process's live folder.  Two engines on one data folder therefore
// never delete or overwrite each other's files (#6034 wiped every .conv file of a shared folder at start), and a crashed
// engine's files go at the next start.  The files themselves are session files (conversation_file.hpp: a temporary name,
// then a rename; bounded reads), so an entry exists only once it is complete.
//
// Budget: min(32 GiB, 25% of the free space), never below the free-space floor; a write reserves its estimate first and
// the reservation counts until the write ends (temporary files included).
//
// Sharing (--conversation-spill-peer): the replicas of one model on one host each keep their own folder and read the
// others' as well.  A peer folder is opened without its lock, nothing in it is written, evicted or deleted, and its
// entries are listed read-only beside this process's own, so a conversation one replica parked is restored by any of
// them.  A peer's serial carries the folder's number in its high bits, so two folders never collide on a serial.

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <process.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#endif
#endif

namespace strata::core {

/// The SSD tier's size: min(32 GiB, 25% of `free_bytes`), and never more than what keeps `floor_bytes` free.
inline uint64_t spill_default_budget(uint64_t free_bytes, uint64_t floor_bytes) {
    if (free_bytes <= floor_bytes) return 0;
    uint64_t b = free_bytes / 4;
    if (b > (uint64_t(32) << 30)) b = uint64_t(32) << 30;
    if (b > free_bytes - floor_bytes) b = free_bytes - floor_bytes;
    return b;
}

/// What the tier holds and has promised: `used` (written entries) + `reserved` (writes in flight) never pass `cap`.
struct SpillBudget {
    uint64_t cap = 0, used = 0, reserved = 0;
    bool reserve(uint64_t n) {
        if (n > cap || used + reserved > cap - n) return false;
        reserved += n;
        return true;
    }
    /// A write ended: its reservation goes; `written` bytes stay (0 when it failed).  A file larger than its reservation is
    /// the caller's to remove when used would pass the cap (fits_after).
    void finish(uint64_t reserved_n, uint64_t written) {
        reserved -= reserved_n < reserved ? reserved_n : reserved;
        used += written;
    }
    bool over() const { return used + reserved > cap; }
    void drop(uint64_t n) { used -= n < used ? n : used; }
};

namespace spill_detail {
inline bool is_namespace_name(const std::string& n) {
    const size_t dash = n.find('-');
    if (dash == std::string::npos || dash == 0 || n.size() != dash + 17) return false;
    for (size_t i = 0; i < dash; ++i) if (n[i] < '0' || n[i] > '9') return false;
    for (size_t i = dash + 1; i < n.size(); ++i)
        if (!((n[i] >= '0' && n[i] <= '9') || (n[i] >= 'a' && n[i] <= 'f'))) return false;
    return true;
}
/// `fp-<16 hex>`: the stable folder of one model fingerprint (--conversation-spill-persist)
inline std::string persist_name(uint64_t fingerprint) {
    char b[32];
    std::snprintf(b, sizeof b, "fp-%016llx", (unsigned long long) fingerprint);
    return b;
}
inline bool is_persist_name(const std::string& n) {
    if (n.size() != 19 || n.compare(0, 3, "fp-") != 0) return false;
    for (size_t i = 3; i < n.size(); ++i)
        if (!((n[i] >= '0' && n[i] <= '9') || (n[i] >= 'a' && n[i] <= 'f'))) return false;
    return true;
}
#if defined(_WIN32)
using LockHandle = HANDLE;
inline LockHandle no_lock() { return INVALID_HANDLE_VALUE; }
inline LockHandle try_lock(const std::filesystem::path& p) {
    return CreateFileW(p.wstring().c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
}
inline void unlock(LockHandle h) { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); }
inline unsigned long own_pid() { return (unsigned long) _getpid(); }
#else
using LockHandle = int;
inline LockHandle no_lock() { return -1; }
inline LockHandle try_lock(const std::filesystem::path& p) {
    const int fd = ::open(p.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) { ::close(fd); return -1; }
    return fd;
}
inline void unlock(LockHandle fd) { if (fd >= 0) ::close(fd); }
inline unsigned long own_pid() { return (unsigned long) ::getpid(); }
#endif
/// The calling thread gives way (the SSD tier's background writer, P2 step 2c): on Linux nice +10 and the lowest best-effort I/O
/// level (not the idle class, which a steady stream of expert reads could starve - and a starved writer would hold the serve loop
/// at its next push); on Windows a below-normal thread priority; elsewhere nothing.  Best effort: a refusal changes nothing.
inline void lower_thread_priority() {
#if defined(_WIN32)
    (void) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__linux__)
    const long tid = ::syscall(SYS_gettid);
    (void) ::setpriority(PRIO_PROCESS, (id_t) tid, 10);
    constexpr int kWhoProcess = 1, kClassBestEffort = 2, kLowest = 7, kClassShift = 13;
    (void) ::syscall(SYS_ioprio_set, kWhoProcess, (int) tid, (kClassBestEffort << kClassShift) | kLowest);
#endif
}
}  // namespace spill_detail

/// Whether a conversation is worth writing to the SSD tier: reading it back (and writing it first) must cost less than reading its
/// prompt again.  A parked image has a fixed-size running state (about 236 MB on Qwen3.8-Flash-Next) whatever its length, so a short
/// conversation is cheaper to re-read than to round-trip through the disk, and a long one is not (l620, RTX PRO 5000: a 51-token
/// conversation re-read in about 220 ms against 120 ms written + 220 ms read back; an 8K one 1.6 s against about 0.5 s).  The speeds
/// are this engine's own, measured as it runs (moving averages; defaults until the first measurement: 2 tokens per ms - a mid-range
/// card's prompt speed - and 1 GB/s each way).  The prompt speed is learned only from passes of at least kMinTokens fresh tokens, so
/// a request's fixed costs do not make re-reading look slow.
struct SpillCost {
    static constexpr int64_t kMinTokens = 512;
    static constexpr double kAlpha = 0.3, kMargin = 1.25;
    double reread_tokens_per_ms = 2.0;
    double write_bytes_per_ms = 1.0e6, read_bytes_per_ms = 1.0e6;
    static void blend(double& avg, double sample) {
        if (sample > 0.0 && sample < 1e300) avg = avg * (1.0 - kAlpha) + sample * kAlpha;
    }
    void saw_prompt(int64_t tokens, double ms) { if (tokens >= kMinTokens && ms > 0.0) blend(reread_tokens_per_ms, (double) tokens / ms); }
    void saw_write(uint64_t bytes, double ms) { if (bytes > 0 && ms > 0.0) blend(write_bytes_per_ms, (double) bytes / ms); }
    void saw_read(uint64_t bytes, double ms) { if (bytes > 0 && ms > 0.0) blend(read_bytes_per_ms, (double) bytes / ms); }
    double reread_ms(int64_t tokens) const { return tokens > 0 ? (double) tokens / reread_tokens_per_ms : 0.0; }
    double round_trip_ms(uint64_t bytes) const { return (double) bytes / write_bytes_per_ms + (double) bytes / read_bytes_per_ms; }
    bool worth(int64_t tokens, uint64_t bytes) const { return reread_ms(tokens) > kMargin * round_trip_ms(bytes); }
};

/// This process's spill folder.  open() makes `<root>`, cleans the dead folders and takes its own; the destructor gives the
/// lock back and removes its own folder (an orderly end; after a crash the next start's clean_dead does it).
class SpillNamespace {
public:
    SpillNamespace() = default;
    SpillNamespace(const SpillNamespace&) = delete;
    SpillNamespace& operator=(const SpillNamespace&) = delete;
    ~SpillNamespace() { close(); }

    /// `persist_fp`: the model fingerprint whose stable folder `<root>/fp-<hex>` is taken instead of a per-process one (it and its
    /// files outlive the process).  The folders of other fingerprints nobody holds are removed; when the stable folder is held by a
    /// live engine, this one falls back to its own per-process folder (persistent() false).
    bool open(const std::filesystem::path& root, std::string& error, size_t* cleaned = nullptr,
              const uint64_t* persist_fp = nullptr) {
        close();
        std::error_code ec;
        std::filesystem::create_directories(root, ec);
        if (ec || !std::filesystem::is_directory(root, ec) || std::filesystem::is_symlink(root, ec)) {
            error = "spill folder " + root.string() + " cannot be used" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        const std::string keep = persist_fp ? spill_detail::persist_name(*persist_fp) : std::string();
        const size_t n = clean_dead(root, persist_fp != nullptr, keep);
        if (cleaned) *cleaned = n;
        if (persist_fp) {
            const std::filesystem::path pdir = root / keep;
            std::error_code e3;
            if (!std::filesystem::is_symlink(pdir, e3) && (std::filesystem::is_directory(pdir, e3) || std::filesystem::create_directory(pdir, e3))) {
                const spill_detail::LockHandle h = spill_detail::try_lock(pdir / ".lock");
                if (h != spill_detail::no_lock()) {
                    lock_ = h;
                    root_ = root;
                    dir_ = pdir;
                    persistent_ = true;
                    return true;
                }
            }
        }
        std::random_device rd;
        char name[64];
        std::snprintf(name, sizeof name, "%lu-%08x%08x", spill_detail::own_pid(), (unsigned) rd(), (unsigned) rd());
        const std::filesystem::path dir = root / name;
        if (!std::filesystem::create_directory(dir, ec) || ec) {
            error = "spill folder " + dir.string() + " cannot be made" + (ec ? ": " + ec.message() : std::string());
            return false;
        }
        lock_ = spill_detail::try_lock(dir / ".lock");
        if (lock_ == spill_detail::no_lock()) {
            std::filesystem::remove_all(dir, ec);
            error = "spill folder " + dir.string() + ": its lock cannot be taken";
            return false;
        }
        root_ = root;
        dir_ = dir;
        return true;
    }
    /// Opens the stable folder of `persist_fp` under `root` for READING only: its owner keeps writing it, so no lock is taken,
    /// no folder is made and nothing is cleaned.  This is how the other replicas' tiers are read (--conversation-spill-peer).
    bool open_readonly(const std::filesystem::path& root, std::string& error, const uint64_t* persist_fp) {
        close();
        if (!persist_fp) { error = "a shared spill folder needs the model's fingerprint"; return false; }
        std::error_code ec;
        const std::filesystem::path pdir = root / spill_detail::persist_name(*persist_fp);
        if (std::filesystem::is_symlink(pdir, ec) || !std::filesystem::is_directory(pdir, ec)) {
            error = "spill folder " + pdir.string() + " is not there";
            return false;
        }
        root_ = root;
        dir_ = pdir;
        persistent_ = true;
        readonly_ = true;
        return true;
    }
    void close() {
        if (dir_.empty()) return;
        spill_detail::unlock(lock_);
        lock_ = spill_detail::no_lock();
        if (!persistent_) {
            std::error_code ec;
            std::filesystem::remove_all(dir_, ec);
        }
        persistent_ = false;
        readonly_ = false;
        dir_.clear();
    }
    bool persistent() const { return persistent_; }
    bool readonly() const { return readonly_; }
    bool is_open() const { return !dir_.empty(); }
    const std::filesystem::path& dir() const { return dir_; }
    /// the file of parked conversation `serial` (a session file; written to a temporary name first by session_file_write)
    std::filesystem::path file_for(uint64_t serial) const {
        return dir_ / ("conv-" + std::to_string(serial) + ".session");
    }

    /// Removes the folders under `root` that are named like a namespace, are real folders (not links) and whose lock can be
    /// taken - no process holds them.  Returns how many went.  Everything else under `root` is left alone.
    /// With `persist`, the unheld `fp-<hex>` folders other than `keep` go too (another model's spilled conversations).
    static size_t clean_dead(const std::filesystem::path& root, bool persist = false, const std::string& keep = {}) {
        size_t n = 0;
        std::error_code ec;
        for (std::filesystem::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
            const std::filesystem::path p = it->path();
            std::error_code e2;
            if (it->is_symlink(e2) || !it->is_directory(e2) || !(spill_detail::is_namespace_name(p.filename().string()) ||
                (persist && spill_detail::is_persist_name(p.filename().string()) && p.filename().string() != keep))) continue;
            const spill_detail::LockHandle h = spill_detail::try_lock(p / ".lock");
            if (h == spill_detail::no_lock()) continue;   // a live engine holds it (or it cannot be checked): kept
            spill_detail::unlock(h);
            std::filesystem::remove_all(p, e2);
            if (!e2) ++n;
        }
        return n;
    }

private:
    std::filesystem::path root_, dir_;
    spill_detail::LockHandle lock_ = spill_detail::no_lock();
    bool persistent_ = false;
    bool readonly_ = false;   // a peer's folder: opened to be read, never locked, cleaned or removed
};

/// The SSD tier's entries: parked conversations written as session files into this process's namespace, oldest first.
/// What stays in RAM per entry is only what matching needs: the token ids and picture keys of its live state and of each
/// checkpoint (no running state, no K/V).  put() deletes the oldest entries when the budget needs the room, and never
/// leaves a partial file behind; take() reads an entry back under the caller's read limits and removes it either way (a
/// file that does not read back is not tried again).
/// Thread-safe (P2 step 2c: a background writer puts while the serve loop matches and takes): the entry list and the budget are
/// under one lock, a file is written and read outside it, and an entry is reached by its serial (an index can shift when the
/// writer drops the oldest).  An entry is listed only once its file is complete.
class ConversationSpill {
public:
    struct Entry {
        uint64_t serial = 0;
        std::filesystem::path file;
        struct Part { int64_t lo, hi; uint64_t bytes; };
        std::vector<Part> layout;                        // empty on the original single-stage path
        uint64_t binding = 0, bytes = 0, index_bytes = 0;
        size_t parts() const { return layout.empty() ? 1 : layout.size(); }
        uint64_t charge() const { return bytes + index_bytes; }
        std::filesystem::path part_file(size_t k) const {
            if (!k) return file;
            auto p = file;
            return p.replace_extension(".s" + std::to_string(k) + ".session");
        }
        bool cvec = false;
#ifdef STRATA_WITH_LOOP
        uint64_t loop_key = 0;
#endif
        uint64_t used = 0;                               // last use (written, matched-and-read): the least recently used goes first
        std::filesystem::file_time_type fresh{};         // TTL clock: published or last read back in full (the index's mtime)
        int reading = 0;                                 // reads in flight: never expired under them
        bool peer = false;                               // parked by another replica: read-only here (never evicted, never deleted)
        ConversationCheckpoint live;                     // ids and images only
        std::vector<ConversationCheckpoint> checkpoints;   // ids and images only
    };

    /// `persist`: the tier lives in the stable folder of persist->model and keeps its entries across restarts: those of the files
    /// whose identity is `*persist` (model and config) are adopted (`*adopted` counts them, oldest use first), any other file of
    /// that folder is deleted.  The folders of other fingerprints go.  Reads leave the entries in place; a per-process folder
    /// (persist null, or the stable one held by another engine) behaves as before.
    /// `size` (persistent only): the cap from the bytes of this tier's own adopted entries, validated and held exclusively -
    /// they are disk the tier already has, so a tier that filled the disk to its floor keeps them across a restart.  Without
    /// it, or for a per-process folder, `cap` stands.  Either way what exceeds the cap goes, oldest first (dropped_to_fit()).
    /// `min_cap`: a final cap under it is no tier: open() then fails (with `error`) before anything is fitted, and leaves the
    /// stable folder's valid entries on the disk for a later start with more room.
    bool open(const std::filesystem::path& root, uint64_t cap, std::string& error, size_t* cleaned = nullptr,
              const SessionFileIdentity* persist = nullptr, size_t* adopted = nullptr,
              const std::vector<std::filesystem::path>& peers = {}, const std::function<uint64_t(uint64_t)>& size = {},
              uint64_t min_cap = 0) {
        std::lock_guard<std::mutex> lk(mu_);
        entries_.clear();
        peers_.clear();
        budget_ = SpillBudget{cap, 0, 0};
        tick_ = 0;
        next_serial_ = 1;
        expired_.clear();
        fitted_ = 0;   // (this start's count, not the sum over every open)
        if (adopted) *adopted = 0;
        const bool ok = ns_.open(root, error, cleaned, persist ? &persist->model : nullptr);
        if (ok && ns_.persistent()) {
            adopt_locked(*persist, ns_.dir());
            if (size) budget_.cap = size(budget_.used);   // (used: the own adopted entries only, before any peer is listed)
        }
        if (ok && budget_.cap < min_cap) {   // no tier: nothing is evicted for a tier that will not run
            const size_t kept = entries_.size();
            error = "the SSD tier would have " + std::to_string(budget_.cap >> 20) + " MiB, under its " +
                    std::to_string(min_cap >> 20) + " MiB minimum" +
                    (kept ? " (" + std::to_string(kept) + " saved conversation" + (kept == 1 ? "" : "s") + " kept on the disk)"
                          : std::string());
            entries_.clear();   // (forgotten here, not deleted: a stable folder keeps its files; a per-process one is empty)
            budget_ = SpillBudget{0, 0, 0};
            ns_.close();
            return false;
        }
        if (ok && ns_.persistent()) {
            fit_locked();
            if (adopted) *adopted = entries_.size();
        }
        if (ok && persist) {   // the other replicas' folders: read-only, listed beside our own entries
            peer_id_ = *persist;
            for (const auto& p : peers) peers_.push_back(Peer{p, nullptr});
            for (size_t k = 0; k < peers_.size(); ++k) {
                std::string why;
                auto pn = std::make_unique<SpillNamespace>();
                if (!pn->open_readonly(peers_[k].path, why, &persist->model)) {
                    std::fprintf(stderr, "strata serve: conversation cache: the shared spill folder %s is not read yet (%s)\n",
                                 peers_[k].path.string().c_str(), why.c_str());
                    continue;
                }
                peers_[k].ns = std::move(pn);
                adopt_locked(*persist, peers_[k].ns->dir(), true, peer_prefix(k));
            }
        }
        last_peer_scan_ = std::chrono::steady_clock::now();
        return ok;
    }
    bool persistent() const { std::lock_guard<std::mutex> lk(mu_); return ns_.persistent(); }
    /// --conversation-spill-ttl-s: a persistent tier's own entries go once they were neither published nor read back in full
    /// for `seconds` (0: never).  Set before open().  `clock` (tests) replaces the file clock.
    void set_ttl(int64_t seconds, std::function<std::filesystem::file_time_type()> clock = {}) {
        std::lock_guard<std::mutex> lk(mu_);
        ttl_s_ = seconds > 0 ? seconds : 0;
        if (clock) now_ = std::move(clock);
    }
    /// Removes the own entries past the TTL (idle maintenance; also done at open and before every match).  How many went.
    size_t expire() { std::lock_guard<std::mutex> lk(mu_); return expire_locked(); }
    /// valid entries the last start dropped (least recently used first) because they no longer fit the cap
    size_t dropped_to_fit() const { std::lock_guard<std::mutex> lk(mu_); return fitted_; }
    /// own entries the last start found past the TTL (removed, not adopted)
    size_t expired_at_start() const { std::lock_guard<std::mutex> lk(mu_); return expired_at_start_; }
    bool enabled() const { std::lock_guard<std::mutex> lk(mu_); return enabled_locked(); }
    size_t size() const { std::lock_guard<std::mutex> lk(mu_); return entries_.size(); }
    /// how many other replicas' folders are being read
    size_t peer_folders() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& p : peers_) if (p.ns) ++n;
        return n;
    }
    uint64_t bytes() const { std::lock_guard<std::mutex> lk(mu_); return budget_.used; }
    uint64_t cap() const { std::lock_guard<std::mutex> lk(mu_); return budget_.cap; }
    SpillBudget budget() const { std::lock_guard<std::mutex> lk(mu_); return budget_; }
    Entry entry(size_t i) const { std::lock_guard<std::mutex> lk(mu_); return entries_.at(i); }
    /// A persistent tier keeps a saved prefix until a longer snapshot is published, and refuses the longer one when both
    /// cannot fit (room_beside_prefix_locked).  True when that refusal is certain before the snapshot exists - the longer one
    /// is at least as large as a saved prefix of it - so a caller need not capture it first.
    bool refuses_longer(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec,
#ifdef STRATA_WITH_LOOP
                        uint64_t loop_key,
#endif
                        const std::vector<ConversationCheckpoint>& checks) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_locked() || !ns_.persistent()) return false;
        uint64_t held = budget_.reserved, largest = 0;
        for (const auto& old : entries_)
#ifdef STRATA_WITH_LOOP
            if (!old.peer && old.live.ids.size() <= ids.size() && superseded_by(old, ids, imgs, cvec, loop_key, checks)) {
#else
            if (!old.peer && old.live.ids.size() <= ids.size() && superseded_by(old, ids, imgs, cvec, checks)) {
#endif
                held = sat(held, old.charge());
                largest = std::max(largest, old.charge());
            }
        return largest > 0 && (held > budget_.cap || largest > budget_.cap - held);
    }
    /// put() of `image` (its tokens, pictures and checkpoints' tokens are read; `bytes`: its size with its state) would pass the
    /// tier's own rules and the disk floor now, by an estimate of its files' size.  For a caller that has to give something up
    /// before the write; the write can still fail in a file operation.  `keep_serial`: as put()'s.
    bool would_take(const SavedConversation& image, uint64_t bytes, const SessionWriteOptions& options, uint64_t keep_serial = 0) const {
        uint64_t need = sat(bytes, uint64_t(1) << 20), others = 0, credit = 0;
        const auto index = [&](const ConversationCheckpoint& c) { need = sat(need, 16 + c.ids.size() * sizeof(int32_t) + c.imgs.size() * 16); };
        index(image.live);
        for (const auto& c : image.checkpoints) index(c);
        std::string why;
        std::filesystem::path dir;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const bool keep = ns_.persistent();
            if (!admissible_locked(image, need, keep, keep_serial, why)) return false;
            others = budget_.reserved;
            credit = eviction_credit_locked(image, need, keep, keep_serial);
            dir = ns_.dir();
        }
        return space_ok(dir, need, others, credit, options, why);
    }
    /// A write of an image of `bytes` would evict other entries first (the cap is full): a caller short of time skips it
    /// rather than evict for a write that may not finish
    bool needs_room(uint64_t bytes) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_locked()) return false;
        const uint64_t need = sat(bytes, uint64_t(1) << 20);
        return need > budget_.cap || budget_.used + budget_.reserved > budget_.cap - need;
    }
    /// The own entry that saves most of this conversation: this very state, else the version of it with the most tokens (the
    /// newer one when equal; 0: none).  What the idle and stop writes of the other conversations must not push out while this
    /// one is live (put's `keep_serial`).
    uint64_t saved_version(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec,
#ifdef STRATA_WITH_LOOP
                           uint64_t loop_key,
#endif
                           const std::vector<ConversationCheckpoint>& checks) const {
        std::lock_guard<std::mutex> lk(mu_);
        std::tuple<bool, size_t, uint64_t> best{false, 0, 0};   // (this very state, tokens, serial)
        for (const auto& e : entries_)
#ifdef STRATA_WITH_LOOP
            if (!e.peer && superseded_by(e, ids, imgs, cvec, loop_key, checks))
#else
            if (!e.peer && superseded_by(e, ids, imgs, cvec, checks))
#endif
                best = std::max(best, {e.live.ids == ids && e.live.imgs == imgs, e.live.ids.size(), e.serial});
        return std::get<2>(best);
    }
    /// `serial` went because of its age (--conversation-spill-ttl-s), not for room
    bool expired(uint64_t serial) const { std::lock_guard<std::mutex> lk(mu_); return expired_.count(serial) != 0; }
    /// the entry `serial` (a copy), if it is still listed
    std::optional<Entry> find(uint64_t serial) const {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        return i == SIZE_MAX ? std::nullopt : std::optional<Entry>(entries_[i]);
    }
    std::filesystem::path dir() const { std::lock_guard<std::mutex> lk(mu_); return ns_.dir(); }

    /// Writes `image` as an entry (its serial in `*serial_out`).  False (with `error`) when the tier is off, the image is larger
    /// than the whole tier, the disk floor (`options.min_free_bytes`) refuses it, or the write failed; nothing of this call is
    /// then left on the disk.  The file is written outside the lock, under a budget reserved for it.
    /// `*kind` (when given): SessionError::storage when it was refused or failed for disk space (the floor, or the disk full),
    /// io when a file operation failed (or the write was cancelled) - both may succeed when tried again later; none otherwise.
    /// `keep_serial`: an entry the cap never evicts for this write (0: none); without room beside it the write is refused before
    /// anything goes.  Only a longer version of the same conversation still replaces it.
    bool put(const SavedConversation& image, const SessionFileIdentity& id, std::string& error,
             uint64_t* serial_out = nullptr, const SessionWriteOptions& options = {}, SessionError* kind = nullptr,
             uint64_t keep_serial = 0) {
        SessionError none = SessionError::none, &why = kind ? *kind : none;
        why = SessionError::none;
        if (!image.stage_images.empty()) return put_split(image, id, error, serial_out, options, why, keep_serial);
        Entry e;
        e.live = stub(image.live);
        for (const auto& c : image.checkpoints) e.checkpoints.push_back(stub(c));
        e.cvec = image.cvec;
#ifdef STRATA_WITH_LOOP
        e.loop_key = image.loop_key;
#endif
        const bool keep = persistent();   // a persistent tier charges the index and keeps the prefix until this is published
        const uint64_t index = keep ? encode_index(e, id).size() : 0;   // (its size does not depend on the values)
        const uint64_t need = (uint64_t) image.bytes() + (uint64_t(1) << 20) + index;   // payload, tables, index
        uint64_t others = 0;
        std::filesystem::path files[2];   // the session file, its index
        if (!reserve_for(image, need, keep, keep_serial, options, error, why, others)) return false;
        // whichever way it ends without the entry listed, an exception too: no file of it stays, and its reservation goes
        bool listed = false, threw = false;
        try {
            {
                std::lock_guard<std::mutex> lk(mu_);
                e.serial = next_serial_++;
                files[0] = ns_.file_for(e.serial);
            }
            const auto& f = e.file = files[0];
            files[1] = meta_path(f);
            SessionWriteOptions o = options;   // the floor holds for the file, its index and the other writes in flight
            if (o.min_free_bytes) o.min_free_bytes = sat(sat(o.min_free_bytes, index), others);
            size_t written = 0;
            SessionStatus st;
            bool ok = session_file_write(f.string(), image, id, written, error, o, &st);
            if (!ok && (st.error == SessionError::storage || st.error == SessionError::io)) why = st.error;
            e.bytes = written;
            if (ok && keep && !meta_write(f, e, id, options, error, &why)) {   // outside the lock, like the session file
                error = "the entry's index file could not be written: " + error;
                ok = false;
            }
            if (ok) {
                std::lock_guard<std::mutex> lk(mu_);
                const uint64_t serial = e.serial;
                e.index_bytes = index;
                e.fresh = now_();
                e.used = ++tick_;
                const uint64_t charge = e.charge();
                entries_.push_back(std::move(e));
                budget_.finish(need, charge);
                listed = true;
                if (serial_out) *serial_out = serial;
                // the same conversation grown: an entry whose tokens are a prefix of this one's is served by this one in full
                for (size_t i = entries_.size() - 1; i-- > 0;)
                    if (superseded_by(entries_[i], image)) drop_locked(i);
                while (budget_.over() && entries_.size() > 1) {   // (a file larger than its estimate; never the new entry or the kept one)
                    const size_t victim = lru_locked(serial, keep_serial);
                    if (victim == SIZE_MAX) break;
                    drop_locked(victim);
                }
                return true;
            }
        } catch (...) {
            if (listed) return true;   // (it is saved; only an entry it replaces may be left)
            threw = true;
        }
        unwritten(need, files, 2);
        if (threw) error = "the entry could not be written";
        return false;
    }

    /// The entry and the prefix it gives `prompt`, by the RAM cache's rule (ConversationCache::best): its live state or a
    /// checkpoint, same pictures, same steering; ties prefer the newest.  Reach it by `serial` (find / take_serial).
    template <class Token>
#ifdef STRATA_WITH_LOOP
    ConversationCache::Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
                                  bool cvec, uint64_t loop_key = 0) {
#else
    ConversationCache::Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec) {
#endif
        std::lock_guard<std::mutex> lk(mu_);
        expire_locked();   // (in memory, no directory scan: an expired entry is never offered)
        ConversationCache::Match m = best_locked(prompt, images, cvec
#ifdef STRATA_WITH_LOOP
                                                 , loop_key
#endif
                                                 );
        if (m.tokens == 0 && !peers_.empty() && peers_stale_locked()) {
            refresh_peers_locked();   // (a replica may have parked a conversation since the last look)
            m = best_locked(prompt, images, cvec
#ifdef STRATA_WITH_LOOP
                            , loop_key
#endif
                            );
        }
        return m;
    }

    /// Reads entry `serial` back into `out` (bounded by `limits`, the identity checked) and removes the entry.  False: `out` is
    /// unchanged and the entry is gone (or was not there).  The file is read outside the lock: the entry leaves the list first.
    /// A persistent tier keeps an entry that was refused only for RAM (`*ram_short`: limits.admit said no, or an allocation
    /// failed): the file is intact and reads back once RAM allows.  A layer split's entry needs `later`: one set of read
    /// limits per later stage, on that stage's device.
    bool take_serial(uint64_t serial, const SessionFileIdentity& id, const SessionReadLimits& limits, SavedConversation& out,
                     std::string& error, bool* ram_short = nullptr, const std::vector<SessionReadLimits>* later = nullptr) {
        Entry split;
        if (ram_short) *ram_short = false;
        std::filesystem::path f;
        bool peer = false, keep = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            expire_locked();
            const size_t i = index_locked(serial);
            if (i == SIZE_MAX) { error = "no such SSD entry"; return false; }
            if ((later ? later->size() : 0) != entries_[i].parts() - 1) {
                error = "wrong number of spill stages";
                return false;
            }
            if (!entries_[i].layout.empty()) split = entries_[i];
            f = entries_[i].file;
            peer = entries_[i].peer;
            keep = peer || ns_.persistent();
            entries_[i].used = ++tick_;
            if (keep) ++entries_[i].reading;
            if (!keep) {
                budget_.drop(entries_[i].bytes);
                entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            }
        }
        SavedConversation image;
        size_t read = 0;
        SessionStatus st;
        bool ok = false;
        try {
            if (split.layout.empty()) {
                ok = session_file_read(f.string(), id, image, read, error, limits, &st);
            } else if (limits.admit && !limits.admit(session_read_peak_bytes(split.bytes), error)) {
                st.error = SessionError::memory;
            } else {
                for (size_t k = 0; k < split.parts(); ++k) {
                    const auto& bound = k == 0 ? limits : (*later)[k - 1];
                    SavedConversation part;
                    ok = session_file_read(split.part_file(k).string(), part_id(split, id, k), part, read, error, bound, &st);
                    if (!ok) break;
                    const auto& spec = split.layout[k];
                    if (read != spec.bytes || part.layer_lo != spec.lo || part.layer_hi != spec.hi ||
                        !matches(split, part) || (k && part.geometry != image.geometry)) {
                        error = "stage does not match the spill index";
                        ok = false;
                        break;
                    }
                    if (!k) image = std::move(part);
                    else image.stage_images.push_back(std::move(part));
                }
            }
        } catch (const std::bad_alloc&) {
            st.error = SessionError::memory;
            error = "not enough RAM to read it";
        }
        const bool short_of_ram = !ok && st.error == SessionError::memory;
        if (ram_short) *ram_short = short_of_ram;
        if (!keep) {
            std::error_code ec;
            std::filesystem::remove(f, ec);
        } else {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t i = index_locked(serial);
            if (i != SIZE_MAX) --entries_[i].reading;
            if (i != SIZE_MAX && ok && !peer) {   // read back in full: a restart finds it again, and its TTL starts over
                entries_[i].fresh = now_();
                std::error_code ec;
                std::filesystem::last_write_time(meta_path(f), entries_[i].fresh, ec);
            } else if (i != SIZE_MAX && !ok && !short_of_ram) {
                if (entries_[i].peer) entries_.erase(entries_.begin() + (std::ptrdiff_t) i);   // (another replica's file stays)
                else drop_locked(i);   // (a file that does not read back is not tried again; one refused for RAM is)
            }
        }
        if (ok) out = std::move(image);
        return ok;
    }
    bool take(size_t i, const SessionFileIdentity& id, const SessionReadLimits& limits, SavedConversation& out, std::string& error) {
        uint64_t serial = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (i >= entries_.size()) { error = "no such SSD entry"; return false; }
            serial = entries_[i].serial;
        }
        return take_serial(serial, id, limits, out, error);
    }

    void drop(size_t i) { std::lock_guard<std::mutex> lk(mu_); drop_locked(i); }
    /// Drops entry `serial` and its file; false when it was not listed.
    bool drop_serial(uint64_t serial) {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t i = index_locked(serial);
        if (i == SIZE_MAX) return false;
        drop_locked(i);
        return true;
    }
    /// A snapshot of the same conversation is being parked, grown past these tokens: deletes the entries (file and index file)
    /// whose live tokens are a prefix of `image_live` (same steering and pictures) - they would never be read again.  Returns the
    /// token counts of the deleted entries.
#ifdef STRATA_WITH_LOOP
    std::vector<size_t> drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs,
                                        bool cvec, uint64_t loop_key = 0, const std::vector<ConversationCheckpoint>& checks = {}) {
#else
    std::vector<size_t> drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& imgs, bool cvec,
                                        const std::vector<ConversationCheckpoint>& checks = {}) {
#endif
        std::lock_guard<std::mutex> lk(mu_);
        if (entries_.empty()) return {};
        std::vector<size_t> out;
        for (size_t i = entries_.size(); i-- > 0;)
#ifdef STRATA_WITH_LOOP
            if (superseded_by(entries_[i], ids, imgs, cvec, loop_key, checks)) { out.push_back(entries_[i].live.ids.size()); drop_locked(i); }
#else
            if (superseded_by(entries_[i], ids, imgs, cvec, checks)) { out.push_back(entries_[i].live.ids.size()); drop_locked(i); }
#endif
        return out;
    }
    /// Drops every entry and keeps the tier open (#879: after non-finite logits no parked conversation is kept).  Returns how many.
    size_t clear() {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t n = entries_.size();
        while (!entries_.empty()) drop_locked(entries_.size() - 1);
        return n;
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!ns_.persistent()) while (!entries_.empty()) drop_locked(entries_.size() - 1);   // (a stable folder keeps its entries)
        entries_.clear();
        peers_.clear();
        ns_.close();
    }

private:
    bool enabled_locked() const { return ns_.is_open() && budget_.cap > 0; }
    size_t index_locked(uint64_t serial) const {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (entries_[i].serial == serial) return i;
        return SIZE_MAX;
    }
    bool persistent_now() const { std::lock_guard<std::mutex> lk(mu_); return ns_.persistent(); }
    /// `conv-<serial>.session` / `.meta`: the serial in a file name (false for anything else)
    static bool serial_of(const std::filesystem::path& p, uint64_t& out) {
        const std::string n = p.stem().string();
        if (n.size() < 6 || n.compare(0, 5, "conv-") != 0) return false;
        out = 0;
        for (size_t i = 5; i < n.size(); ++i) { if (n[i] < '0' || n[i] > '9') return false; out = out * 10 + (uint64_t)(n[i] - '0'); }
        return true;
    }
    /// a peer folder's serials live above ours: folder k's serial s is `((k + 1) << 32) | s`
    static uint64_t peer_prefix(size_t k) { return (uint64_t)(k + 1) << 32; }
    bool peers_stale_locked() const {
        return std::chrono::steady_clock::now() - last_peer_scan_ >= std::chrono::milliseconds(2000);
    }
    /// Re-reads the peer folders (mu_ held, at most every two seconds on a miss): a folder that appeared is opened, the entries
    /// another replica parked since the last look are listed, and the ones whose file went are forgotten.  Nothing in a peer's
    /// folder is written, evicted or deleted.
    void refresh_peers_locked() {
        last_peer_scan_ = std::chrono::steady_clock::now();
        for (size_t k = 0; k < peers_.size(); ++k) {
            if (!peers_[k].ns) {
                std::string why;
                auto pn = std::make_unique<SpillNamespace>();
                if (!pn->open_readonly(peers_[k].path, why, &peer_id_.model)) continue;
                peers_[k].ns = std::move(pn);
            }
            const std::filesystem::path dir = peers_[k].ns->dir();
            const uint64_t prefix = peer_prefix(k);
            std::error_code ec;
            std::vector<uint64_t> there;
            for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
                if (it->path().extension() != ".meta") continue;
                uint64_t serial = 0;
                if (serial_of(it->path(), serial)) there.push_back(prefix | serial);
            }
            for (size_t i = entries_.size(); i-- > 0;) {   // (the other replica evicted them)
                if (!entries_[i].peer || (entries_[i].serial >> 32) != (uint64_t)(k + 1)) continue;
                if (std::find(there.begin(), there.end(), entries_[i].serial) == there.end())
                    entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            }
            adopt_locked(peer_id_, dir, true, prefix);   // (lists what is new; a listed serial is skipped)
        }
    }
    template <class Token>
#ifdef STRATA_WITH_LOOP
    ConversationCache::Match best_locked(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
                                         bool cvec, uint64_t loop_key = 0) const {
#else
    ConversationCache::Match best_locked(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images,
                                         bool cvec) const {
#endif
        ConversationCache::Match m;
        for (size_t i = entries_.size(); i-- > 0;) {
            const Entry& e = entries_[i];
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key) continue;
#else
            if (e.cvec != cvec) continue;
#endif
            auto consider = [&](const ConversationCheckpoint& c, bool live) {
                const int64_t n = conversation_prefix(c, prompt, images);
                if (n > m.tokens) m = {i, n, live, e.serial};
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
        return m;
    }
    static std::filesystem::path meta_path(std::filesystem::path f) { return f.replace_extension(".meta"); }
    /// the least recently used entry this process wrote, but not `keep_a` or `keep_b` (serials; 0: none).  SIZE_MAX: none - a
    /// peer's entries are never evicted here
    size_t lru_locked(uint64_t keep_a = 0, uint64_t keep_b = 0) const {
        size_t b = SIZE_MAX;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const uint64_t s = entries_[i].serial;
            if (entries_[i].peer || s == keep_a || s == keep_b) continue;
            if (b == SIZE_MAX || entries_[i].used < entries_[b].used) b = i;
        }
        return b;
    }
    /// `e` is a prefix (equal or shorter) of `ids`, same steering and pictures: the newer snapshot serves every resume `e` could
    static bool superseded_by(const Entry& e, const std::vector<int32_t>& ids,
                              const std::vector<ConversationImageKey>& imgs, bool cvec,
#ifdef STRATA_WITH_LOOP
                              uint64_t loop_key,
#endif
                              const std::vector<ConversationCheckpoint>& checks) {
        const size_t n = e.live.ids.size();
#ifdef STRATA_WITH_LOOP
        if (n != 0 && e.cvec == cvec && e.loop_key == loop_key &&
            conversation_rewritten_tail_held(e, ids, imgs, checks))
            return true;   // the same conversation, its tail re-rendered by the client
        if (n == 0 || e.cvec != cvec || e.loop_key != loop_key || n > ids.size() ||
#else
        if (n != 0 && e.cvec == cvec && conversation_rewritten_tail_held(e, ids, imgs, checks))
            return true;   // the same conversation, its tail re-rendered by the client
        if (n == 0 || e.cvec != cvec || n > ids.size() ||
#endif
            !std::equal(e.live.ids.begin(), e.live.ids.end(), ids.begin())) return false;
        for (const auto& k : e.live.imgs) {   // its pictures are the first ones of the image's
            bool found = false;
            for (const auto& m : imgs) if (m == k) { found = true; break; }
            if (!found) return false;
        }
        size_t within = 0;
        for (const auto& m : imgs) if (m.start < (int64_t) n) ++within;
        return within == e.live.imgs.size();
    }
    static bool superseded_by(const Entry& e, const SavedConversation& image) {
#ifdef STRATA_WITH_LOOP
        return superseded_by(e, image.live.ids, image.live.imgs, image.cvec, image.loop_key, image.checkpoints);
#else
        return superseded_by(e, image.live.ids, image.live.imgs, image.cvec, image.checkpoints);
#endif
    }
    // The index file beside a persistent entry (`conv-N.meta`): what matching needs, so a restart adopts the entry without reading
    // its session file.  Written after the session file is complete, by a temporary name and a rename.
    template <class T> static void put_pod(std::string& b, const T& v) { b.append((const char*) &v, sizeof v); }
    static void put_ckpt(std::string& b, const ConversationCheckpoint& c) {
        put_pod(b, (uint64_t) c.ids.size());
        if (!c.ids.empty()) b.append((const char*) c.ids.data(), c.ids.size() * sizeof(int32_t));
        put_pod(b, (uint64_t) c.imgs.size());
        for (const auto& k : c.imgs) { put_pod(b, k.start); put_pod(b, k.hash); }
    }
    static constexpr size_t kMaxStages = 64, kMaxIndex = size_t(1) << 28;
    static bool matches(const Entry& e, const SavedConversation& image) {
#ifdef STRATA_WITH_LOOP
        if (e.loop_key != image.loop_key) return false;
#endif
        if (e.cvec != image.cvec || e.live.ids != image.live.ids || e.live.imgs != image.live.imgs ||
            e.checkpoints.size() != image.checkpoints.size()) return false;
        for (size_t j = 0; j < e.checkpoints.size(); ++j)
            if (e.checkpoints[j].ids != image.checkpoints[j].ids || e.checkpoints[j].imgs != image.checkpoints[j].imgs)
                return false;
        return true;
    }
    // A valid session from a different group or stage must fail even when its length and prompt match.
    static SessionFileIdentity part_id(const Entry& e, SessionFileIdentity id, size_t k) {
        if (!e.layout.empty()) {
            SessionIdentityBuilder b(id.config);
            b.u64("SPM3", e.binding);
            b.u64("stage", k);
            id.config = b.digest();
        }
        return id;
    }
    static std::string encode_index(Entry& e, const SessionFileIdentity& id) {
        const bool split = !e.layout.empty();
        uint64_t loop = 0;
#ifdef STRATA_WITH_LOOP
        loop = e.loop_key;
#endif
        std::string b = split ? "SPM3" : loop ? "SPM2" : "SPM1";
        if (split) {
            std::random_device rd;
            put_pod(b, (uint32_t) e.parts());
            put_pod(b, (uint64_t(rd()) << 32) | uint64_t(rd()));
            for (const auto& p : e.layout) { put_pod(b, p.lo); put_pod(b, p.hi); put_pod(b, p.bytes); }
        }
        put_pod(b, id.model); put_pod(b, id.config);
        put_pod(b, (uint8_t) e.cvec);
        if (split || loop) put_pod(b, loop);
        put_pod(b, e.bytes);
        put_ckpt(b, e.live);
        put_pod(b, (uint64_t) e.checkpoints.size());
        for (const auto& c : e.checkpoints) put_ckpt(b, c);
        if (split) {
            e.binding = session_hash64(b.data(), b.size(), e.serial);
            put_pod(b, e.binding);
        }
        return b;
    }
    static bool meta_write(const std::filesystem::path& f, Entry& e, const SessionFileIdentity& id,
                           const SessionWriteOptions& options, std::string& error, SessionError* kind = nullptr) {
        const std::string b = encode_index(e, id);
        const std::filesystem::path m = meta_path(f);
        if (!session_space_ok(m.string(), b.size(), options, error, kind)) return false;
        std::filesystem::path t = m;
        t += ".tmp";
        {
            std::FILE* fp = std::fopen(t.string().c_str(), "wb");
            if (!fp) return false;
            const bool ok = std::fwrite(b.data(), 1, b.size(), fp) == b.size();
            if (std::fclose(fp) != 0 || !ok) { std::error_code ec; std::filesystem::remove(t, ec); return false; }
        }
        std::error_code ec;
        std::filesystem::rename(t, m, ec);
        if (ec) { std::filesystem::remove(t, ec); return false; }
        return true;
    }
    struct Rd {
        const std::string& b; size_t at = 0; bool bad = false;
        template <class T> T pod() { T v{}; if (bad || at + sizeof v > b.size()) { bad = true; return v; } std::memcpy(&v, b.data() + at, sizeof v); at += sizeof v; return v; }
    };
    static bool get_ckpt(Rd& r, ConversationCheckpoint& c, uint64_t file_bytes) {
        const uint64_t n = r.pod<uint64_t>();
        if (r.bad || n > file_bytes || n > (r.b.size() - r.at) / sizeof(int32_t)) return false;
        c.ids.resize((size_t) n);
        if (n) std::memcpy(c.ids.data(), r.b.data() + r.at, (size_t) n * sizeof(int32_t));
        r.at += (size_t) n * sizeof(int32_t);
        const uint64_t m = r.pod<uint64_t>();
        if (r.bad || m > (r.b.size() - r.at) / 16) return false;
        for (uint64_t i = 0; i < m; ++i) { ConversationImageKey k; k.start = r.pod<int64_t>(); k.hash = r.pod<uint64_t>(); c.imgs.push_back(k); }
        return !r.bad;
    }
    static bool decode_index(const std::string& b, Entry& e, const SessionFileIdentity& id, uint64_t cap) {
        if (b.size() < 4 || b.size() > kMaxIndex) return false;
        const bool split = b.compare(0, 4, "SPM3") == 0, loop = b.compare(0, 4, "SPM2") == 0;
        if (!split && !loop && b.compare(0, 4, "SPM1") != 0) return false;
        Rd r{b, 4};
        e.index_bytes = b.size();   // every persistent entry is charged its index (put does the same)
        uint64_t total = 0;
        if (split) {
            if (b.size() < 16 || b.size() > cap) return false;
            std::memcpy(&e.binding, b.data() + b.size() - 8, 8);
            if (e.binding != session_hash64(b.data(), b.size() - 8, e.serial)) return false;
            const auto count = r.pod<uint32_t>();
            if (count < 2 || count > kMaxStages) return false;
            (void) r.pod<uint64_t>();   // nonce in the binding
            for (uint32_t k = 0; k < count; ++k) {
                const auto lo = r.pod<int64_t>(), hi = r.pod<int64_t>();
                const auto n = r.pod<uint64_t>();
                if (r.bad || lo != (k ? e.layout.back().hi : 0) || hi <= lo || !n || n > cap - total) return false;
                total += n;
                e.layout.push_back({lo, hi, n});
            }
        }
        if (r.pod<uint64_t>() != id.model || r.pod<uint64_t>() != id.config) return false;
        const auto cvec = r.pod<uint8_t>();
        if (cvec > 1) return false;
        e.cvec = cvec != 0;
        const auto key = (loop || split) ? r.pod<uint64_t>() : 0;
#ifdef STRATA_WITH_LOOP
        e.loop_key = key;
#else
        if (loop || key) return false;
#endif
        e.bytes = r.pod<uint64_t>();
        if (r.bad || !e.bytes || (split && (e.bytes != total || e.charge() > cap)) ||
            !get_ckpt(r, e.live, e.bytes)) return false;
        const auto nc = r.pod<uint64_t>();
        // Even an empty checkpoint takes 72 bytes in each session and owns several vectors in memory.
        // Bound both before materialising stubs from a small or malformed index.
        const uint64_t smallest = split ? std::min_element(e.layout.begin(), e.layout.end(),
            [](const Entry::Part& x, const Entry::Part& y) { return x.bytes < y.bytes; })->bytes : e.bytes;
        if (r.bad || nc > (b.size() - r.at) / 16 || nc > smallest / 72 ||
            nc > kMaxIndex / sizeof(ConversationCheckpoint)) return false;
        for (uint64_t i = 0; i < nc; ++i) {
            ConversationCheckpoint c;
            if (!get_ckpt(r, c, e.bytes)) return false;
            e.checkpoints.push_back(std::move(c));
        }
        return !r.bad && r.at == b.size() - (split ? 8 : 0);
    }
    /// Lists the entries `dir` holds (mu_ held): a session file whose index file reads back, whose size is the one written and
    /// whose identity is `id` is adopted, oldest use (the index file's time) first.  `peer`: another replica's folder - nothing
    /// is deleted there, and each serial is prefixed with the folder's number so two folders may hold the same serial.
    size_t adopt_locked(const SessionFileIdentity& id, const std::filesystem::path& dir, bool peer = false, uint64_t prefix = 0) {
        namespace fs = std::filesystem;
        struct Found { Entry e; fs::file_time_type t; };
        std::vector<Found> found;
        std::error_code ec;
        if (!peer) expired_at_start_ = 0;   // (fitted_: reset by open())
        std::vector<fs::path> all;
        for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) all.push_back(it->path());
        if (ec) return 0;
        std::vector<fs::path> seen;
        for (const auto& p : all) {
            if (p.extension() != ".meta") continue;
            uint64_t serial = 0;
            std::error_code e2;
            const fs::path sess = fs::path(p).replace_extension(".session");
            if (!serial_of(p, serial) || !serial || serial > UINT32_MAX ||
                p.filename() != "conv-" + std::to_string(serial) + ".meta") continue;
            Found f;
            f.e.serial = serial;
            f.e.file = sess;
            std::string b;
            // (decoded without the cap: a valid entry larger than a cap shrunk by disk pressure is listed, then dropped
            // below to fit, never removed as if it were a leftover)
            if (!session_index_read(p.string(), kMaxIndex, b) || !decode_index(b, f.e, id, UINT64_MAX)) continue;
            f.t = fs::last_write_time(p, e2);
            if (e2) continue;
            f.e.fresh = f.t;
            if (!peer && overdue(f.e, now_())) { ++expired_at_start_; continue; }   // (its files go below, with the leftovers)
            if (!peer && f.e.fresh != f.t) fs::last_write_time(p, f.e.fresh, e2);   // (a future stamp restarted: once, not per start)
            bool complete = true;
            for (size_t k = 0; k < f.e.parts(); ++k) {
                const auto path = f.e.part_file(k);
                if (!fs::is_regular_file(fs::symlink_status(path, e2)) || e2 || fs::hard_link_count(path, e2) != 1 || e2 ||
                    fs::file_size(path, e2) != (f.e.layout.empty() ? f.e.bytes : f.e.layout[k].bytes) || e2) {
                    complete = false;
                    break;
                }
            }
            if (!complete) continue;
            seen.push_back(p);
            for (size_t k = 0; k < f.e.parts(); ++k) seen.push_back(f.e.part_file(k));
            found.push_back(std::move(f));
        }
        if (!peer) {
            std::sort(seen.begin(), seen.end());
            for (const auto& p : all) {   // whatever is not an adopted entry's file (a .session without index, a leftover temporary)
                if (p.filename() == ".lock") continue;
                const bool listed = std::binary_search(seen.begin(), seen.end(), p);
                if (!listed) { std::error_code e2; fs::remove_all(p, e2); }
            }
        }
        std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.t != b.t ? a.t < b.t : a.e.serial < b.e.serial; });
        for (auto& f : found) {
            f.e.serial = prefix | f.e.serial;
            if (peer && index_locked(f.e.serial) != SIZE_MAX) continue;   // (listed by an earlier look)
            f.e.peer = peer;
            f.e.used = ++tick_;
            if (!peer) {
                if (f.e.serial >= next_serial_) next_serial_ = f.e.serial + 1;
                budget_.used += f.e.charge();
            }
            entries_.push_back(std::move(f.e));
        }
        return entries_.size();
    }
    void fit_locked() {   // the cap is smaller than what was adopted: the least recently used go
        while (budget_.over() && !entries_.empty()) {
            const size_t victim = lru_locked();
            if (victim == SIZE_MAX) break;
            drop_locked(victim);
            ++fitted_;
        }
    }
    // Every file of an entry, its index first: a split group is published by its SPM3 index, so without it the stage files
    // are leftovers that the next start removes.
    static void remove_files(const Entry& e) {
        std::error_code ec;
        std::filesystem::remove(meta_path(e.file), ec);
        for (size_t k = 0; k < e.parts(); ++k) std::filesystem::remove(e.part_file(k), ec);
    }
    bool put_split(const SavedConversation& image, const SessionFileIdentity& id, std::string& error,
                   uint64_t* serial_out, const SessionWriteOptions& options, SessionError& why, uint64_t keep_serial) {
        if (image.stage_images.size() >= kMaxStages) { error = "too many spill stages"; return false; }
        Entry e;
        e.cvec = image.cvec;
#ifdef STRATA_WITH_LOOP
        e.loop_key = image.loop_key;
#endif
        e.live = stub(image.live);
        for (const auto& c : image.checkpoints) e.checkpoints.push_back(stub(c));
        const size_t parts = 1 + image.stage_images.size();
        auto part = [&](size_t k) -> const SavedConversation& { return k ? image.stage_images[k - 1] : image; };
        for (size_t k = 0; k < parts; ++k) {
            const auto& a = part(k);
            uint64_t bytes = 0;
            if (!session_file_size(a, bytes, error)) return false;
            if (bytes > UINT64_MAX - e.bytes) { error = "spill entry too large"; return false; }
            e.bytes += bytes;
            if (a.layer_lo != (k ? e.layout.back().hi : 0) || a.layer_hi <= a.layer_lo ||
                (k && (!a.stage_images.empty() || a.geometry != image.geometry || !matches(e, a)))) {
                error = "inconsistent spill stages";
                return false;
            }
            e.layout.push_back({a.layer_lo, a.layer_hi, bytes});
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_locked() || !ns_.persistent()) { error = "split spill requires persistence"; return false; }
            if (next_serial_ > UINT32_MAX) { error = "spill serial exhausted"; return false; }
            e.serial = next_serial_++;
            e.file = ns_.file_for(e.serial);
        }
        const auto index = encode_index(e, id);
        e.index_bytes = index.size();
        if (index.size() > kMaxIndex || e.bytes > UINT64_MAX - e.index_bytes) { error = "spill entry too large"; return false; }
        const auto need = e.charge();
        std::vector<std::filesystem::path> files{meta_path(e.file)};
        for (size_t k = 0; k < parts; ++k) files.push_back(e.part_file(k));
        uint64_t others = 0;
        if (!reserve_for(image, need, true, keep_serial, options, error, why, others)) return false;   // (its serial stays unused)
        bool ok = true, listed = false, threw = false;
        uint64_t left = e.bytes;   // the stage files not written yet
        try {
            for (size_t k = 0; ok && k < parts; ++k) {
                // the free-space floor holds for the rest of the group: before each part, room for it, the later
                // parts and the index (rechecked per part: other writers can take space while the group is written)
                SessionWriteOptions o = options;
                left -= e.layout[k].bytes;
                if (o.min_free_bytes) o.min_free_bytes = sat(sat(o.min_free_bytes, left), sat(e.index_bytes, others));
                size_t written = 0;
                SessionStatus st;
                ok = session_file_write(e.part_file(k).string(), part(k), part_id(e, id, k), written, error, o, &st);
                if (!ok && (st.error == SessionError::storage || st.error == SessionError::io)) why = st.error;
                if (ok && written != e.layout[k].bytes) { error = "spill size changed during capture"; ok = false; }
            }
            if (ok) ok = session_index_write(meta_path(e.file).string(), index, error, options, &why);
            if (ok) {
                std::lock_guard<std::mutex> lk(mu_);
                e.used = ++tick_;
                e.fresh = now_();
                entries_.push_back(std::move(e));
                budget_.finish(need, need);
                listed = true;
                if (serial_out) *serial_out = entries_.back().serial;
                for (size_t i = entries_.size() - 1; i-- > 0;)
                    if (!entries_[i].peer && superseded_by(entries_[i], image)) drop_locked(i);
                return true;
            }
        } catch (...) {   // (the reservation and every stage file go with any failure)
            if (listed) return true;   // (it is saved; only an entry it replaces may be left)
            threw = true;
        }
        unwritten(need, files.data(), files.size());
        if (threw) error = "a split entry could not be written";
        return false;
    }
    /// A write ended without its entry listed: its files go (outside the lock: nothing names them yet), then its reservation.
    /// The names are made before, so that this needs no memory.
    void unwritten(uint64_t need, const std::filesystem::path* files, size_t n) noexcept {
        std::error_code ec;
        for (size_t i = 0; i < n; ++i) std::filesystem::remove(files[i], ec);
        std::lock_guard<std::mutex> lk(mu_);
        budget_.finish(need, 0);
    }
    static uint64_t sat(uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; }
    /// The tier is on and `need` fits beside what must stay: a persistent tier (`keep`) keeps every saved prefix of `image`
    /// until the new entry is published, and `keep_serial`'s entry stays whatever happens.
    bool admissible_locked(const SavedConversation& image, uint64_t need, bool keep, uint64_t keep_serial, std::string& error) const {
        if (!enabled_locked()) { error = "the SSD tier is off"; return false; }
        if (need > budget_.cap) { error = "larger than the whole SSD tier"; return false; }
        return (!keep && !keep_serial) || room_beside_kept_locked(image, need, keep, keep_serial, error);
    }
    /// Reserves `need` for a write of `image`, evicting for it under the cap; `others`: the writes in flight beside it.
    /// The order matters.  Under the lock: admissible, and what eviction would free (the credit).  Without it: the disk query,
    /// which may block.  Under the lock again: admissible once more, and only then eviction - nothing is evicted for a write the
    /// disk cannot take.  The credit lowers only this first check; every file then checks the real free space.
    bool reserve_for(const SavedConversation& image, uint64_t need, bool keep, uint64_t keep_serial,
                     const SessionWriteOptions& options, std::string& error, SessionError& why, uint64_t& others) {
        uint64_t credit = 0;
        std::filesystem::path dir;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!admissible_locked(image, need, keep, keep_serial, error)) return false;
            others = budget_.reserved;
            credit = eviction_credit_locked(image, need, keep, keep_serial);
            dir = ns_.dir();
        }
        if (!space_ok(dir, need, others, credit, options, error)) { why = SessionError::storage; return false; }
        std::lock_guard<std::mutex> lk(mu_);
        if (!admissible_locked(image, need, keep, keep_serial, error)) return false;
        while (!budget_.reserve(need)) {
            const size_t victim = victim_locked(image, keep, keep_serial);
            if (victim == SIZE_MAX) { error = "no room in the SSD tier"; return false; }
            drop_locked(victim);
        }
        return true;
    }
    /// Own, idle, past the TTL.  A stamp more than 5 minutes in the future (the clock was set back; small skew between a
    /// file system's and this clock is tolerated) restarts the entry's TTL instead of expiring it at once or never.
    bool overdue(Entry& e, std::filesystem::file_time_type now) const {
        if (!ttl_s_ || e.peer || e.reading) return false;
        if (e.fresh == std::filesystem::file_time_type{} || e.fresh > now + std::chrono::minutes(5)) { e.fresh = now; return false; }
        return now - e.fresh >= std::chrono::seconds(ttl_s_);
    }
    size_t expire_locked() {
        if (!ttl_s_) return 0;
        const auto now = now_();
        size_t n = 0;
        for (size_t i = entries_.size(); i-- > 0;)
            if (overdue(entries_[i], now)) {
                expired_.insert(entries_[i].serial);
                drop_locked(i);
                ++n;
            }
        return n;
    }
    /// --session-min-free-mib before a write reserves or evicts: room on the disk for this entry and every write still
    /// in flight, plus the floor.  A preflight, not a reservation: another program can still fill the disk afterwards.
    /// `credit`: what the cap's eviction would free first (eviction_credit_locked), never more than the write needs
    static bool space_ok(const std::filesystem::path& dir, uint64_t need, uint64_t others, uint64_t credit,
                         const SessionWriteOptions& options, std::string& error) {
        if (!options.min_free_bytes) return true;
        std::string why;
        const uint64_t want = sat(need, others);
        if (session_space_ok((dir / "space").string(), want > credit ? want - credit : 0, options, why)) return true;
        error = "kept the SSD tier as it is: " + why;
        return false;
    }
    /// A persistent tier (`keep`) keeps every entry this one extends until it is published, and `keep_serial`'s entry stays;
    /// false when `need` does not fit beside them.
    bool room_beside_kept_locked(const SavedConversation& image, uint64_t need, bool keep, uint64_t keep_serial, std::string& error) const {
        uint64_t held = budget_.reserved, kept = 0;
        for (const auto& old : entries_) {
            if (old.peer) continue;
            if (keep && superseded_by(old, image)) held = sat(held, old.charge());
            else if (keep_serial && old.serial == keep_serial) kept = old.charge();
        }
        const auto fits = [&](uint64_t h) { return h <= budget_.cap && need <= budget_.cap - h; };
        if (fits(sat(held, kept))) return true;
        error = fits(held) ? "no room beside the live conversation's saved entry (that one is kept)"
                           : "no room for the longer snapshot beside its saved prefix (the prefix is kept)";
        return false;
    }
    /// The entry the cap's eviction takes next for `image` (never a peer's): a persistent tier (`keep`) the least recently used
    /// that is not a saved prefix of it; a temporary one an entry it extends first, then the least recently used.  Never
    /// `keep_serial`'s.  `gone`: entries already taken in a simulation.  SIZE_MAX: none left.
    size_t victim_locked(const SavedConversation& image, bool keep, uint64_t keep_serial, const std::vector<char>* gone = nullptr) const {
        size_t b = SIZE_MAX;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].peer || (keep_serial && entries_[i].serial == keep_serial) || (gone && (*gone)[i])) continue;
            if (superseded_by(entries_[i], image)) {
                if (keep) continue;   // (kept until this one is published)
                return i;
            }
            if (b == SIZE_MAX || entries_[i].used < entries_[b].used) b = i;
        }
        return b;
    }
    /// The bytes the cap's eviction would free for a write of `need` (the same victims, in the same order), nothing removed
    uint64_t eviction_credit_locked(const SavedConversation& image, uint64_t need, bool keep, uint64_t keep_serial) const {
        std::vector<char> gone(entries_.size(), 0);
        uint64_t used = budget_.used, credit = 0;
        while (need <= budget_.cap && used + budget_.reserved > budget_.cap - need) {
            const size_t v = victim_locked(image, keep, keep_serial, &gone);
            if (v == SIZE_MAX) break;
            gone[v] = 1;
            const uint64_t c = entries_[v].charge();
            used -= c < used ? c : used;
            credit = sat(credit, c);
        }
        return credit;
    }
    void drop_locked(size_t i) {
        if (entries_.at(i).peer) {   // another replica's file: only forgotten here, never deleted
            entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            return;
        }
        remove_files(entries_[i]);
        budget_.drop(entries_[i].charge());
        entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
    }
    static ConversationCheckpoint stub(const ConversationCheckpoint& c) {
        ConversationCheckpoint s;
        s.ids = c.ids;
        s.imgs = c.imgs;
        return s;
    }
    mutable std::mutex mu_;
    size_t fitted_ = 0;   // valid entries the start dropped to fit a smaller cap
    int64_t ttl_s_ = 0;
    size_t expired_at_start_ = 0;
    std::unordered_set<uint64_t> expired_;   // serials this run removed for their age (never reused within a run)
    std::function<std::filesystem::file_time_type()> now_ = [] { return std::filesystem::file_time_type::clock::now(); };
    SpillNamespace ns_;
    /// another replica's SSD tier folder (read-only) and where it lives
    struct Peer { std::filesystem::path path; std::unique_ptr<SpillNamespace> ns; };
    std::vector<Peer> peers_;
    SessionFileIdentity peer_id_{};                     // the identity peer folders are read with
    std::chrono::steady_clock::time_point last_peer_scan_{};
    SpillBudget budget_;
    std::vector<Entry> entries_;
    uint64_t next_serial_ = 1, tick_ = 0;
};

/// The best prefix a parked image gives `prompt`, by the RAM cache's rule (its live state or a checkpoint, same pictures, same
/// steering): for the images the background writer still holds in RAM.  {tokens, live}; tokens 0 = none.
template <class Token>
std::pair<int64_t, bool> conversation_image_prefix(const SavedConversation& s, const std::vector<Token>& prompt,
#ifdef STRATA_WITH_LOOP
                                                   const std::vector<ConversationImageKey>& images, bool cvec,
                                                   uint64_t loop_key = 0) {
#else
                                                   const std::vector<ConversationImageKey>& images, bool cvec) {
#endif
    std::pair<int64_t, bool> m{0, false};
#ifdef STRATA_WITH_LOOP
    if (s.cvec != cvec || s.loop_key != loop_key) return m;
#else
    if (s.cvec != cvec) return m;
#endif
    const int64_t l = conversation_prefix(s.live, prompt, images);
    if (l > m.first) m = {l, true};
    for (const auto& c : s.checkpoints) {
        const int64_t n = conversation_prefix(c, prompt, images);
        if (n > m.first) m = {n, false};
    }
    return m;
}

/// P2 step 2c: writes parked conversations to the SSD tier on its own thread, so a request's park does not wait for the disk.
/// At most one image is written at a time and one waits behind it (push() blocks past that): what the writer holds in RAM is at
/// most two images over the RAM tier's budget, and the physical-RAM gate sees it (it is still allocated).  A written image is not
/// freed on the writer thread: it is handed back (take_done) to be freed - or reused, it is still in RAM - on the caller's
/// thread, the one that owns the cache's allocators.  `write` runs on the writer thread and returns the SSD serial (0: failed).
template <class Item>
class BackgroundWriter {
public:
    struct Done {
        Item item;
        uint64_t serial = 0;   // its SSD entry; 0: the write failed (the image is all there is)
    };
    /// `on_start`: runs first on the writer thread (the serve loop lowers its priority there: spill_detail::lower_thread_priority)
    explicit BackgroundWriter(std::function<uint64_t(const Item&)> write, std::function<void()> on_start = {})
        : write_(std::move(write)), on_start_(std::move(on_start)), th_([this] { if (on_start_) on_start_(); run(); }) {}
    BackgroundWriter(const BackgroundWriter&) = delete;
    BackgroundWriter& operator=(const BackgroundWriter&) = delete;
    /// what is queued is not written (the namespace goes with the process); a write in flight finishes first
    ~BackgroundWriter() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            queue_.clear();
        }
        cv_.notify_all();
        th_.join();
    }
    void push(Item&& it) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return queue_.empty() || stop_; });
        if (stop_) return;
        queue_.push_back(std::move(it));
        cv_.notify_all();
    }
    void wait_idle() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return (queue_.empty() && !busy_) || stop_; });
    }
    /// Waits until the queue is drained and no write is in flight, or `deadline` passes.
    /// Returns true only when idle before `deadline`.
    bool wait_idle_until(std::chrono::steady_clock::time_point deadline) {
        std::unique_lock<std::mutex> lk(mu_);
        return cv_.wait_until(lk, deadline, [&] { return (queue_.empty() && !busy_) || stop_; }) &&
               queue_.empty() && !busy_;
    }
    bool idle() const { std::lock_guard<std::mutex> lk(mu_); return queue_.empty() && !busy_; }
    /// #9664: until a written image is ready to hand back (take_done) or nothing is left to write.  True: one is ready (already
    /// done ones count, so it returns at once); false: the writer is idle (or stopping) with none - waiting gives nothing back.
    bool wait_done() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return !done_.empty() || (queue_.empty() && !busy_) || stop_; });
        return !done_.empty();
    }
    /// the written ones, to free or reuse on this thread
    std::vector<Done> take_done() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Done> out;
        out.swap(done_);
        return out;
    }
    /// the queued ones (not the one in flight) back, unwritten - #879 clears them with the cache
    std::vector<Item> take_queued() {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Item> out;
        for (auto& q : queue_) out.push_back(std::move(q));
        queue_.clear();
        cv_.notify_all();
        return out;
    }
    /// f(const Item&) over every image not yet handed back - queued, in flight, written - under the lock (the writer only
    /// reads an image in flight, so reading it here as well is safe)
    template <class F>
    void for_each_held(F f) const {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& q : queue_) f(q);
        if (inflight_) f(*inflight_);
        for (const auto& d : done_) f(d.item);
    }

private:
    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            inflight_.emplace(std::move(queue_.front()));
            queue_.pop_front();
            busy_ = true;
            cv_.notify_all();   // (a push waiting for room)
            lk.unlock();
            uint64_t serial = 0;
            try { serial = write_(*inflight_); } catch (...) { serial = 0; }
            lk.lock();
            done_.push_back(Done{std::move(*inflight_), serial});
            inflight_.reset();
            busy_ = false;
            cv_.notify_all();
        }
    }
    std::function<uint64_t(const Item&)> write_;
    std::function<void()> on_start_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Item> queue_;
    std::optional<Item> inflight_;
    std::vector<Done> done_;
    bool busy_ = false, stop_ = false;
    std::thread th_;   // (last: it starts once the rest exists)
};

/// What the idle and stop writers did, by conversation state (`key`: the same tokens, images and adapters):
/// written (its serial, while the tier holds it), not to be written again in that state (it left a persistent tier - pushed
/// out for room, expired, or did not read back - or the cost rule or the tier refused it), or refused for disk space or
/// failed in a file operation (tried again in the next idle period).
/// `once` (the parked conversations of a persistent tier): an entry gone from the tier is not written again, or a tier smaller
/// than the parked set would be rewritten without end.  Without it (a temporary tier, and the live conversation, whose entry
/// the idle and stop writes themselves never push out: put's `keep_serial`) it is written again.
/// keep_only() bounds it to the states still parked.  One thread (the serve loop) only.
class SpillWriteGuard {
public:
    /// true: `key` is on the tier (`on_tier(serial)`).  A written key the tier no longer holds is forgotten, and with `once` not
    /// written again (a persistent tier keeps what it reads back, so the entry went for room or did not read back).
    bool held(uint64_t key, const std::function<bool(uint64_t)>& on_tier, bool once) {
        const auto it = done_.find(key);
        if (it == done_.end()) return false;
        if (on_tier(it->second)) return true;
        done_.erase(it);
        if (once) skip_[key] = kGone;
        return false;
    }
    /// true: not to be written now (on the tier, pushed out, refused in this state, or short of space in this period)
    bool skip(uint64_t key, const std::function<bool(uint64_t)>& on_tier, bool once) {
        if (held(key, on_tier, once)) return true;
        const auto it = skip_.find(key);
        return it != skip_.end() && (it->second == kForGood || it->second == period_ || (once && it->second == kGone));
    }
    void written(uint64_t key, uint64_t serial) { done_[key] = serial; skip_.erase(key); }
    /// not written: `again` (disk space or a failed file operation: SessionError::storage, io) is tried again next period;
    /// anything else (refused by the cost rule or the tier's own rules) not in this state
    void refused(uint64_t key, bool again) { skip_[key] = again ? period_ : kForGood; }
    /// a new idle period (a request came in between): refusals for space may be tried again
    void next_period() { if (++period_ == kGone) period_ = 0; }
    /// forgets every state that is not in `keys` (the parked conversations and the live one)
    void keep_only(std::vector<uint64_t> keys) {
        std::sort(keys.begin(), keys.end());
        auto in = [&](uint64_t k) { return std::binary_search(keys.begin(), keys.end(), k); };
        for (auto it = done_.begin(); it != done_.end();) it = in(it->first) ? std::next(it) : done_.erase(it);
        for (auto it = skip_.begin(); it != skip_.end();) it = in(it->first) ? std::next(it) : skip_.erase(it);
    }
    void clear() { done_.clear(); skip_.clear(); }
    size_t size() const { return done_.size() + skip_.size(); }

private:
    static constexpr uint64_t kForGood = UINT64_MAX, kGone = UINT64_MAX - 1;   // refused; written, but gone from the tier
    std::unordered_map<uint64_t, uint64_t> done_;   // key -> serial on the tier
    std::unordered_map<uint64_t, uint64_t> skip_;   // key -> period refused for space, kForGood or kGone
    uint64_t period_ = 0;
};

}  // namespace strata::core
