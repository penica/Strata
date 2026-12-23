// The conversation cache's SSD tier: its folder per engine process and its budget (conversation_spill.hpp).  No GPU, no model.
#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_spill.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <tuple>
#include <cerrno>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <thread>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <new>
#include <string>

// Out of memory at one exact allocation of this thread: the one after `fail_after` others (-1: off), and with `fail_all` every
// later one too.
static thread_local long fail_after = -1;
static thread_local bool fail_all = false, alloc_failed = false;
void* operator new(std::size_t n) {
    if (fail_after == 0) {
        if (!fail_all) fail_after = -1;
        alloc_failed = true;
        throw std::bad_alloc();
    }
    if (fail_after > 0) --fail_after;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
static void (*volatile release)(void*) = std::free;   // (volatile: GCC 14 warns of a mismatch where it inlines only the delete)
void operator delete(void* p) noexcept { release(p); }
void operator delete(void* p, std::size_t) noexcept { release(p); }

using namespace strata::core;
namespace fs = std::filesystem;

namespace {
int checks = 0, failures = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { ++failures; std::fprintf(stderr, "FAIL: %s\n", what); }
}
constexpr uint64_t GiB = uint64_t(1) << 30;
void touch(const fs::path& p) { std::ofstream(p) << "x"; }
// A conversation of `bytes` (capacity = size: an image is charged its capacity), and the same split at layer 20 of 40.
SavedConversation conv(std::vector<int32_t> ids, uint8_t fill, size_t bytes = size_t(1) << 20) {
    SavedConversation s;
    s.live.ids = std::move(ids);
    s.live.gdn.assign(bytes, fill);
    s.live.gdn.shrink_to_fit();
    s.cvec = true;
    return s;
}
SavedConversation split2(std::vector<int32_t> ids, uint8_t fill, size_t bytes = size_t(1) << 16) {
    SavedConversation s = conv(std::move(ids), fill, bytes), stage = s;
    s.layer_hi = 20;
    stage.layer_lo = 20;
    stage.layer_hi = 40;
    s.stage_images.push_back(std::move(stage));
    return s;
}
// the tier's last saved version of `s` (ConversationSpill::saved_version, in either build)
uint64_t saved_version(const ConversationSpill& sp, const SavedConversation& s) {
#ifdef STRATA_WITH_LOOP
    return sp.saved_version(s.live.ids, s.live.imgs, s.cvec, s.loop_key, s.checkpoints);
#else
    return sp.saved_version(s.live.ids, s.live.imgs, s.cvec, s.checkpoints);
#endif
}
}  // namespace

int main() {
    // the budget: min(32 GiB, 25% of the free space), never into the floor
    check(spill_default_budget(400 * GiB, 4 * GiB) == 32 * GiB, "400 GiB free: 32 GiB");
    check(spill_default_budget(40 * GiB, 4 * GiB) == 10 * GiB, "40 GiB free: a quarter, 10 GiB");
    check(spill_default_budget(5 * GiB, 4 * GiB) == 1 * GiB, "5 GiB free, floor 4: the 1 GiB above the floor");
    check(spill_default_budget(4 * GiB, 4 * GiB) == 0 && spill_default_budget(3 * GiB, 4 * GiB) == 0, "at or under the floor: none");
    SpillBudget b{10 * GiB, 0, 0};
    check(b.reserve(6 * GiB) && !b.reserve(5 * GiB) && b.reserve(4 * GiB), "reservations count until the writes end");
    b.finish(6 * GiB, 5 * GiB);
    check(b.used == 5 * GiB && b.reserved == 4 * GiB && !b.over(), "a write ends: its reservation goes, its bytes stay");
    b.finish(4 * GiB, 0);
    check(b.used == 5 * GiB && b.reserved == 0, "a failed write leaves nothing");
    check(!b.reserve(6 * GiB) && b.reserve(5 * GiB), "the cap includes what is written");
    b.finish(5 * GiB, 6 * GiB);
    check(b.over(), "a file larger than its reservation shows as over the cap");
    b.drop(6 * GiB);
    check(!b.over() && b.used == 5 * GiB, "a dropped entry gives its bytes back");
    check(!SpillBudget{0, 0, 0}.reserve(1), "no budget: nothing");

    // the names a clean may touch
    check(spill_detail::is_namespace_name("123-0123456789abcdef"), "pid-16 hex");
    for (const char* n : {"123-0123456789ABCDEF", "123-0123456789abcde", "-0123456789abcdef", "12a-0123456789abcdef",
                          "notes", "123-0123456789abcdef0", "123_0123456789abcdef"})
        check(!spill_detail::is_namespace_name(n), n);

    // the folders: two live engines on one root keep each other's folder; a dead one's goes; nothing else is touched
    std::error_code ec;
    const fs::path root = fs::temp_directory_path() / ("strata-spill-test-" + std::to_string(std::random_device{}()));
    {   // --conversation-spill-persist: a stable folder per model fingerprint; entries survive a restart, LRU at the cap, a grown conversation replaces its prefix
        auto img = [](std::vector<int32_t> ids, uint8_t fill) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.gdn.assign(1 << 20, fill);
            s.cvec = true;
            return s;
        };
        const fs::path proot = fs::temp_directory_path() / ("strata-spill-persist-" + std::to_string(std::random_device{}()));
        fs::remove_all(proot, ec);
        const SessionFileIdentity A{0xa1, 5}, B{0xb2, 5}, A2{0xa1, 6};
        const uint64_t cap = uint64_t(5) << 20;   // three entries (about 1 MiB each, 2 MiB reserved per write)
        std::string e;
        size_t cleaned = 0, adopted = 99;
        {   // run 0: another model leaves an entry
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &B, &adopted) && s.persistent() && adopted == 0, "persist: a first run on a new root");
            check(s.put(img({90, 91}, 1), B, e) && s.size() == 1, "persist: model B's entry");
        }
        check(fs::exists(proot / spill_detail::persist_name(B.model)), "persist: the stable folder outlives the run");
        {   // run 1: model A
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &A, &adopted) && s.persistent() && adopted == 0 && cleaned == 1, "persist: model A's start removes B's folder");
            check(!fs::exists(proot / spill_detail::persist_name(B.model)) && s.dir().filename() == spill_detail::persist_name(A.model), "persist: B's folder gone, A's is fp-<hex>");
            check(s.put(img({1, 2, 3, 4}, 7), A, e) && s.put(img({10, 11}, 8), A, e) && s.put(img({20, 21}, 9), A, e) && s.size() == 3, "persist: three entries written");
            ConversationSpill other;   // a second live engine of the same model: falls back to its own per-process folder
            check(other.open(proot, cap, e, nullptr, &A, &adopted) && !other.persistent() && adopted == 0 && other.dir() != s.dir(), "persist: a second engine of the model gets its own folder");
            other.close();
        }
        {   // run 2: a restart, same fingerprint
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &A, &adopted) && adopted == 3 && s.size() == 3 && s.bytes() > 0, "restart: the three entries are adopted");
            auto m = s.best(std::vector<int32_t>{1, 2, 3, 4, 9}, {}, true);
            check(m.tokens == 4 && m.live, "restart: found by token prefix");
            SavedConversation back;
            {   // a read refused for RAM (limits.admit says no) leaves the entry in place: it reads back once RAM allows
                SessionReadLimits tight;
                tight.admit = [](uint64_t, std::string& w) { w = "short"; return false; };
                bool ram_short = false;
                std::string e3;
                check(!s.take_serial(m.serial, A, tight, back, e3, &ram_short) && ram_short && back.live.ids.empty(),
                      "RAM refusal: no read, reported as short of RAM");
                check(s.size() == 3 && s.find(m.serial), "RAM refusal: the entry stays");
            }
            check(s.take_serial(m.serial, A, {}, back, e) && back.live.ids == std::vector<int32_t>({1, 2, 3, 4}) &&
                  back.live.gdn == std::vector<uint8_t>(1 << 20, 7), "restart: read back byte for byte");
            check(s.size() == 3 && s.find(m.serial), "a read leaves the entry in place");
            // least recently USED goes at the cap: {10,11} was written after {1,2,3,4} but the read made {1,2,3,4} the freshest
            check(s.put(img({30, 31}, 4), A, e) && s.size() == 3, "LRU: a fourth at the cap");
            check(s.best(std::vector<int32_t>{10, 11, 0}, {}, true).tokens == 0, "LRU: the least recently used ({10,11}) went");
            check(s.best(std::vector<int32_t>{1, 2, 3, 4, 0}, {}, true).tokens == 4 && s.best(std::vector<int32_t>{20, 21, 0}, {}, true).tokens == 2 &&
                  s.best(std::vector<int32_t>{30, 31, 0}, {}, true).tokens == 2, "LRU: the read one and the others stay");
            // supersede: the same conversation grown replaces its prefix once published.  A persistent tier keeps the prefix
            // until then, so at the cap the room for both comes from the least recently used other entry ({20,21})
            const auto old = s.best(std::vector<int32_t>{1, 2, 3, 4, 0}, {}, true);
            const fs::path oldf = s.find(old.serial)->file;
            check(s.put(img({1, 2, 3, 4, 5, 6}, 6), A, e) && s.size() == 2 && !fs::exists(oldf) && !s.find(old.serial), "supersede: P+Q replaces P");
            check(s.best(std::vector<int32_t>{20, 21, 0}, {}, true).tokens == 0 && s.best(std::vector<int32_t>{30, 31, 0}, {}, true).tokens == 2,
                  "supersede: the least recently used other entry makes the room; the newer stays");
            check(s.best(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 0}, {}, true).tokens == 6, "supersede: the grown one serves the resume");
        }
        {   // a snapshot parked in RAM that extends a spilled one deletes it (file, index file, entry) at once; a restart finds the newest
            ConversationSpill s;
            std::string e2;
            size_t ad = 0;
            check(s.open(proot, cap, e2, nullptr, &A, &ad), "drop: open");
            while (s.size() > 0) s.drop(0);
            check(s.put(img({1, 2, 3}, 1), A, e2) && s.put(img({50, 51}, 2), A, e2) && s.size() == 2, "drop: two spilled");
            const auto old = s.best(std::vector<int32_t>{1, 2, 3, 0}, {}, true);
            const fs::path oldf = s.find(old.serial)->file;
            const fs::path oldm = fs::path(oldf).replace_extension(".meta");
            check(fs::exists(oldf) && fs::exists(oldm), "drop: the files are there");
            check(s.drop_superseded({1, 2}, {}, true).empty() && s.drop_superseded({1, 2, 3, 4}, {}, false).empty() && s.size() == 2,
                  "drop: a shorter or a differently steered image supersedes nothing");
            const auto gone = s.drop_superseded({1, 2, 3, 4, 5}, {}, true);
            check(gone == std::vector<size_t>({3}) && s.size() == 1 && !fs::exists(oldf) && !fs::exists(oldm) && !s.find(old.serial),
                  "drop: the superseded spill is deleted with its index file and entry");
            check(s.put(img({1, 2, 3, 4, 5, 6}, 3), A, e2) && s.size() == 2, "drop: the newest is spilled later");
        }
        {   // restart adoption: only the newest snapshot of the conversation is found
            ConversationSpill s;
            size_t ad = 0;
            check(s.open(proot, cap, e, nullptr, &A, &ad) && ad == 2 && s.size() == 2, "adopt: two entries after the drop");
            bool short_one = false;
            for (size_t k = 0; k < s.size(); ++k) if (s.entry(k).live.ids.size() == 3) short_one = true;
            check(s.best(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7}, {}, true).tokens == 6 && !short_one, "adopt: the newest serves the conversation");
        }
        {   // #6833: two agents on one engine for a long time: the folder never passes the cap, and an appending conversation keeps one entry
            ConversationSpill s;
            std::string e3;
            size_t ad = 0;
            check(s.open(proot, cap, e3, nullptr, &A, &ad), "churn: open");
            while (s.size() > 0) s.drop(0);
            auto files_on_disk = [&]() {
                size_t n = 0;
                std::error_code fec;
                for (const auto& f : fs::directory_iterator(s.dir(), fec))
                    if (f.is_regular_file() && f.path().filename() != ".lock") ++n;
                return n;
            };
            bool within_cap = true, files_bounded = true;
            uint64_t peak = 0;
            size_t most_files = 0;
            std::vector<int32_t> x = {1, 2, 3}, y = {500, 501, 502};
            for (int turn = 0; turn < 40; ++turn) {   // agent X and agent Y, each appending a turn, parked one whole snapshot per turn
                x.push_back(10 + turn);
                (void) s.drop_superseded(x, {}, true);
                SavedConversation sx = img(x, 1);
                within_cap = within_cap && s.put(std::move(sx), A, e3);
                y.push_back(600 + turn);
                (void) s.drop_superseded(y, {}, true);
                SavedConversation sy = img(y, 2);
                within_cap = within_cap && s.put(std::move(sy), A, e3);
                peak = std::max<uint64_t>(peak, s.bytes());
                most_files = std::max(most_files, files_on_disk());
                files_bounded = files_bounded && s.bytes() <= cap;
            }
            check(within_cap && files_bounded && peak <= cap, "churn: 80 parked snapshots of two appending agents never pass the cap");
            check(s.size() == 2 && files_on_disk() == 4, "churn: one entry (file and index file) per conversation is left");
            check(most_files <= 6, "churn: the folder never holds more than the cap's three entries");
            std::vector<int32_t> px = x, py = y;   // (the next turn's prompt: the parked tokens and one more)
            px.push_back(-1);
            py.push_back(-1);
            check(s.best(px, {}, true).tokens == (int64_t) x.size() && s.best(py, {}, true).tokens == (int64_t) y.size(),
                  "churn: each agent's resume finds its newest snapshot");
            // many unrelated conversations (the evictions of a busy engine): the oldest-used go at the cap, their files with them
            for (int c = 0; c < 40; ++c) {
                SavedConversation sc = img({7000 + c, 7001 + c, 7002 + c}, 3);
                check(s.put(std::move(sc), A, e3), "churn: an unrelated conversation spills");
                peak = std::max<uint64_t>(peak, s.bytes());
                most_files = std::max(most_files, files_on_disk());
            }
            check(peak <= cap && s.size() <= 3 && files_on_disk() <= 6, "churn: forty unrelated conversations: the LRU tier stays under the cap");
        }
        {   // the same model, other settings: the files are not this run's
            ConversationSpill s;
            check(s.open(proot, cap, e, nullptr, &A2, &adopted) && adopted == 0 && s.size() == 0, "restart: another config fingerprint adopts nothing");
        }
        {   // restart: another model fingerprint
            ConversationSpill s;
            check(s.open(proot, cap, e, &cleaned, &B, &adopted) && adopted == 0 && s.size() == 0 && cleaned == 1, "restart: another model fingerprint deletes the entries");
            check(!fs::exists(proot / spill_detail::persist_name(A.model)), "restart: the old folder is gone");
        }
        {   // a damaged index file: that entry is dropped, the others are adopted
            ConversationSpill s;
            check(s.open(proot, cap, e, nullptr, &A, &adopted) && s.put(img({1, 2}, 1), A, e) && s.put(img({3, 4}, 1), A, e), "damage: two entries");
            const fs::path f0 = s.entry(0).file;
            s.close();
            fs::resize_file(fs::path(f0).replace_extension(".meta"), 9, ec);
            ConversationSpill t;
            check(t.open(proot, cap, e, nullptr, &A, &adopted) && adopted == 1 && !fs::exists(f0), "damage: a cut index file drops its entry");
        }
        fs::remove_all(proot, ec);
    }
    fs::remove_all(root, ec);
    {
        SpillNamespace a, b2;
        std::string err;
        check(a.open(root, err) && a.is_open() && fs::is_directory(a.dir()), "the first engine's folder");
        touch(a.file_for(7));
        const fs::path dead = root / "4242-0123456789abcdef";
        fs::create_directories(dead);
        touch(dead / "conv-1.session");                               // a crashed engine's file, no lock file left
        const fs::path dead2 = root / "4243-fedcba9876543210";
        fs::create_directories(dead2);
        touch(dead2 / ".lock");                                       // a crashed engine's lock file, nobody holds it
        fs::create_directories(root / "keepme");
        touch(root / "keepme" / "conv-1.session");
        touch(root / "notes.txt");
        size_t cleaned = 99;
        check(b2.open(root, err, &cleaned), "a second engine on the same root");
        check(cleaned == 2 && !fs::exists(dead) && !fs::exists(dead2), "the two dead folders went");
        check(fs::exists(a.file_for(7)), "the first engine's live folder and file stay");
        check(fs::exists(root / "keepme" / "conv-1.session") && fs::exists(root / "notes.txt"), "nothing else under the root is touched");
        check(a.dir() != b2.dir() && a.file_for(7) != b2.file_for(7), "each engine writes its own files");
#if !defined(_WIN32)
        const fs::path outside = fs::temp_directory_path() / ("strata-spill-outside-" + std::to_string(std::random_device{}()));
        fs::create_directories(outside);
        touch(outside / "keep.txt");
        fs::create_directory_symlink(outside, root / "4244-0123456789abcdef", ec);
        check(!ec && SpillNamespace::clean_dead(root) == 0 && fs::exists(outside / "keep.txt"), "a link named like a folder is never followed");
        fs::remove(root / "4244-0123456789abcdef", ec);
        fs::remove_all(outside, ec);
#endif
        const fs::path adir = a.dir();
        a.close();
        check(!fs::exists(adir) && fs::exists(b2.dir()), "an orderly end removes its own folder only");
    }
    check(fs::exists(root) && !fs::exists(root / "4242-0123456789abcdef"), "both engines ended");
    std::string err;
    check(!SpillNamespace().open(root / "notes.txt" / "sub", err) && !err.empty(), "a root that cannot be a folder is refused with a reason");

    {   // an agent conversation (its reply re-rendered by the client): the parked newer snapshot deletes the spilled older one
        auto agent = [](std::vector<int32_t> ids, std::vector<std::vector<int32_t>> ckpts) {
            SavedConversation s;
            s.live.ids = std::move(ids);
            s.live.gdn.assign(1 << 20, 3);
            s.cvec = true;
            for (auto& k : ckpts) { ConversationCheckpoint c; c.ids = std::move(k); c.gdn.assign(4096, 4); s.checkpoints.push_back(std::move(c)); }
            return s;
        };
        std::vector<int32_t> root, body, old_tail, new_tail;
        for (int32_t i = 1; i <= 40; ++i) root.push_back(i);
        for (int32_t i = 100; i < 180; ++i) body.push_back(i);
        for (int32_t i = 500; i < 520; ++i) old_tail.push_back(i);
        for (int32_t i = 600; i < 630; ++i) new_tail.push_back(i);
        auto join = [](std::vector<int32_t> a, const std::vector<int32_t>& b) { a.insert(a.end(), b.begin(), b.end()); return a; };
        const auto mid = join(root, std::vector<int32_t>(body.begin(), body.begin() + 40));
        const fs::path d = fs::temp_directory_path() / ("strata-spill-agent-" + std::to_string(std::random_device{}()));
        const SessionFileIdentity id{31, 41};
        std::string er;
        ConversationSpill sp;
        check(sp.open(d, uint64_t(64) << 20, er), "agent: the tier opens");
        const auto older = join(join(root, body), old_tail);
        check(sp.put(agent(older, {root, mid, join(join(root, body), std::vector<int32_t>(old_tail.begin(), old_tail.begin() + 10))}), id, er) &&
              sp.size() == 1, "agent: the older snapshot is spilled");
        const auto next = join(join(join(root, body), new_tail), std::vector<int32_t>{700, 701});
        const ConversationCheckpoint kroot = [&] { ConversationCheckpoint c; c.ids = root; return c; }();
        const ConversationCheckpoint kmid = [&] { ConversationCheckpoint c; c.ids = mid; return c; }();
#ifdef STRATA_WITH_LOOP
#define SPILL_CHAIN(...) 0, __VA_ARGS__
#else
#define SPILL_CHAIN(...) __VA_ARGS__
#endif
        check(sp.drop_superseded(next, {}, true).empty() && sp.size() == 1, "agent: without the chain nothing is known");
        check(sp.drop_superseded(next, {}, true, SPILL_CHAIN({kroot})).empty() && sp.size() == 1, "agent: a chain without the checkpoint keeps it");
        check(sp.drop_superseded(next, {}, true, SPILL_CHAIN({kroot, kmid})) == std::vector<size_t>({older.size()}) && sp.size() == 0,
              "agent: the chain holds the deepest checkpoint the new prompt extends: deleted");
        std::error_code ec2;
        fs::remove_all(d, ec2);
    }
    // the entries: written as session files, the oldest go first, matched like the RAM cache, read back exactly
    {
        auto img = [](std::vector<int32_t> ids, uint8_t fill, std::vector<int32_t> ckpt = {}) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.gdn.assign(1 << 20, fill);                  // 1 MiB of running state
            s.cvec = true;
            if (!ckpt.empty()) { ConversationCheckpoint c; c.ids = ckpt; c.gdn.assign(4096, (uint8_t) (fill + 1)); s.checkpoints.push_back(c); }
            return s;
        };
        const SessionFileIdentity id{11, 22};
        ConversationSpill sp;
        // room for two entries of ~2 MiB each (1 MiB payload + the 1 MiB margin per write)
        check(sp.open(root, (uint64_t(7) << 19), err) && sp.enabled(), "the tier opens");
        check(sp.put(img({1, 2, 3, 4}, 7, {1, 2}), id, err) && sp.put(img({5, 6, 7}, 9), id, err) && sp.size() == 2, "two entries written");
        const fs::path first = sp.entry(0).file;
        check(fs::exists(first) && fs::exists(sp.entry(1).file), "their files exist");
        check(sp.bytes() == sp.entry(0).bytes + sp.entry(1).bytes && sp.budget().reserved == 0, "the budget counts what is written");
        check(sp.put(img({8, 9}, 3), id, err) && sp.size() == 2 && !fs::exists(first), "a third pushes out the oldest, its file deleted");
        auto m = sp.best(std::vector<int32_t>{5, 6, 7, 1}, {}, true);
        check(m.tokens == 3 && m.live && sp.entry(m.index).live.ids == std::vector<int32_t>({5, 6, 7}), "a prompt finds the entry it continues");
        check(sp.best(std::vector<int32_t>{1, 2, 3, 4}, {}, true).tokens == 0, "a dropped entry is not found");
        check(sp.best(std::vector<int32_t>{5, 6, 7, 1}, {}, false).tokens == 0, "other steering: not found");
        SavedConversation back;
        const fs::path taken = sp.entry(m.index).file;
        check(sp.take(m.index, id, {}, back, err) && back.live.ids == std::vector<int32_t>({5, 6, 7}) &&
              back.live.gdn == std::vector<uint8_t>(1 << 20, 9), "taken back byte for byte");
        check(sp.size() == 1 && !fs::exists(taken) && sp.bytes() == sp.entry(0).bytes, "a taken entry leaves the tier");
        // a checkpoint match
        check(sp.put(img({20, 21, 22, 23}, 5, {20, 21}), id, err), "an entry with a checkpoint");
        auto mc = sp.best(std::vector<int32_t>{20, 21, 99}, {}, true);
        check(mc.tokens == 2 && !mc.live, "a prompt that shares only the checkpoint finds it");
        // another model's identity: refused, the entry goes, out unchanged
        SavedConversation keep = img({1}, 1);
        check(!sp.take(mc.index, SessionFileIdentity{11, 23}, {}, keep, err) && keep.live.ids == std::vector<int32_t>({1}), "another identity: refused");
        check(sp.size() == 1, "the refused entry is gone");
        // a cut file: refused by the bounded read
        {
            const fs::path f = sp.entry(0).file;
            fs::resize_file(f, fs::file_size(f) / 2, ec);
            SavedConversation x;
            check(!ec && !sp.take(0, id, {}, x, err) && sp.size() == 0 && !fs::exists(f), "a cut file is refused and removed");
        }
        // larger than the whole tier: refused, nothing written
        ConversationSpill small;
        std::string e2;
        check(small.open(root, 1 << 20, e2) && !small.put(img({1, 2}, 4), id, e2) && !e2.empty(), "an image larger than the tier is refused");
        size_t files = 0;
        for (auto& x : fs::directory_iterator(small.dir())) if (x.path().filename() != ".lock") ++files;
        check(files == 0, "nothing of a refused put is left on the disk");
        small.close();
        // #879: clear() drops every entry and its file, the tier stays open
        check(sp.put(img({30, 31}, 2), id, err) && sp.put(img({40, 41}, 2), id, err) && sp.size() == 2, "two more entries");
        const fs::path c0 = sp.entry(0).file, c1 = sp.entry(1).file;
        check(sp.clear() == 2 && sp.size() == 0 && sp.bytes() == 0 && !fs::exists(c0) && !fs::exists(c1), "clear() drops them and their files");
        check(sp.drop_superseded({30, 31, 32}, {}, true).empty(), "drop_superseded on an empty tier returns empty");
        check(sp.enabled() && fs::is_directory(sp.dir()) && sp.put(img({50}, 1), id, err) && sp.size() == 1, "the tier stays open after clear()");
        sp.close();
    }
    {   // the cost rule, with l620's measured speeds (a 236 MB image written in 120 ms, read back in 220 ms; 5 prompt tokens per ms)
        SpillCost c;
        check(c.reread_tokens_per_ms == 2.0 && c.round_trip_ms(2000000) == 4.0, "the defaults: 2 tokens per ms, 1 GB/s each way");
        for (int i = 0; i < 40; ++i) {
            c.saw_prompt(8000, 1600.0);
            c.saw_write(236000000, 120.0);
            c.saw_read(236000000, 220.0);
        }
        check(c.reread_tokens_per_ms > 4.99 && c.reread_tokens_per_ms < 5.01, "the prompt speed converges to the measured one");
        check(c.round_trip_ms(236000000) > 339.0 && c.round_trip_ms(236000000) < 341.0, "the round trip converges to 120 + 220 ms");
        check(!c.worth(51, 236000000), "a 51-token conversation is not worth the disk (re-read about 10 ms of tokens)");
        check(!c.worth(2000, 264000000), "a 2K one is not either here (400 ms against about 1.25 x 380 ms)");
        check(c.worth(8000, 350000000), "an 8K one is (1600 ms against about 1.25 x 504 ms)");
        const SpillCost before = c;
        c.saw_prompt(100, 1.0);       // fewer than kMinTokens: a request's fixed costs, not the prompt speed
        c.saw_prompt(4000, 0.0);      // no time: ignored
        c.saw_write(0, 5.0);          // nothing written: ignored
        c.saw_read(1000, -1.0);       // a clock that went back: ignored
        check(c.reread_tokens_per_ms == before.reread_tokens_per_ms && c.write_bytes_per_ms == before.write_bytes_per_ms &&
              c.read_bytes_per_ms == before.read_bytes_per_ms, "samples that say nothing about the speeds are ignored");
        SpillCost slow;   // a card that reads prompts at 1 token per ms: the same 2K conversation is worth spilling
        for (int i = 0; i < 40; ++i) { slow.saw_prompt(2000, 2000.0); slow.saw_write(264000000, 130.0); slow.saw_read(264000000, 250.0); }
        check(slow.worth(2000, 264000000), "on a slower card a 2K conversation is worth the disk");
        check(!c.worth(0, 1) && !slow.worth(0, 1), "an empty conversation never is");
    }
    {   // 2c: the background writer
        using namespace std::chrono_literals;
        struct Gate {   // holds the writer inside a write until opened
            std::mutex mu; std::condition_variable cv; bool open = false; int entered = 0;
            void enter() { std::unique_lock<std::mutex> lk(mu); ++entered; cv.notify_all(); cv.wait(lk, [&] { return open; }); }
            void release() { { std::lock_guard<std::mutex> lk(mu); open = true; } cv.notify_all(); }
            void wait_entered(int n) { std::unique_lock<std::mutex> lk(mu); cv.wait_for(lk, 5s, [&] { return entered >= n; }); }
        };
        Gate gate;
        std::vector<int> order;
        std::mutex order_mu;
        {
            BackgroundWriter<int> w([&](const int& v) -> uint64_t {
                gate.enter();
                std::lock_guard<std::mutex> lk(order_mu);
                order.push_back(v);
                return v == 3 ? 0 : (uint64_t) v * 10;   // item 3: a failed write
            });
            w.push(1);
            gate.wait_entered(1);
            w.push(2);   // one waits behind the one in flight
            std::atomic<bool> third_in{false};
            std::thread t([&] { w.push(3); third_in = true; });
            std::this_thread::sleep_for(150ms);
            check(!third_in.load(), "a third push waits while one is in flight and one is queued");
            int held = 0;
            w.for_each_held([&](const int&) { ++held; });
            check(held == 2 && !w.idle(), "the queued one and the one in flight are held");
            gate.release();
            t.join();
            check(w.wait_idle_until(std::chrono::steady_clock::now() + 5s), "wait_idle_until returns true once drained");
            check(third_in.load() && w.idle(), "the queue drains");
            auto done = w.take_done();
            check(done.size() == 3 && done[0].item == 1 && done[0].serial == 10 && done[1].item == 2 && done[1].serial == 20 &&
                  done[2].item == 3 && done[2].serial == 0, "written in order, each handed back with its serial (0: failed)");
            check(order == std::vector<int>({1, 2, 3}) && w.take_done().empty(), "handed back once");
        }
        Gate g2;
        std::vector<int> written;
        {
            BackgroundWriter<int> w([&](const int& v) -> uint64_t { g2.enter(); written.push_back(v); return 1; });
            w.push(7);
            g2.wait_entered(1);
            w.push(8);
            auto queued = w.take_queued();
            check(queued.size() == 1 && queued[0] == 8, "take_queued gives the queued one back unwritten");
            w.push(9);   // and the writer takes more after it
            g2.release();
        }   // the destructor: 7 finishes, 9 is not written (queued at the end)
        check(written == std::vector<int>({7}) || written == std::vector<int>({7, 9}),
              "the destructor finishes the write in flight and does not hang");
        {   // #9664: wait_done returns once one image is written, not when the writer is idle
            Gate g3, g4;
            BackgroundWriter<int> w([&](const int& v) -> uint64_t { (v == 1 ? g3 : g4).enter(); return 1; });
            check(!w.wait_done(), "wait_done on an idle writer with nothing written: false at once");
            w.push(1);
            g3.wait_entered(1);
            w.push(2);
            std::atomic<bool> got{false};
            std::thread t([&] { got = w.wait_done(); });
            std::this_thread::sleep_for(100ms);
            check(!got.load(), "wait_done waits while the first is being written");
            g3.release();
            g4.wait_entered(1);   // the first is done, the second is in flight
            t.join();
            check(got.load() && !w.idle() && w.take_done().size() == 1, "wait_done returns with the first written, the second in flight");
            g4.release();
            check(w.wait_done() && w.take_done().size() == 1, "and again for the second");
            check(!w.wait_done(), "then nothing is left to wait for");
        }
        {   // wait_idle_until returns false when a write is still active past the deadline, then true after release
            Gate g5;
            BackgroundWriter<int> w([&](const int&) -> uint64_t { g5.enter(); return 1; });
            w.push(42);
            g5.wait_entered(1);
            check(!w.wait_idle_until(std::chrono::steady_clock::now() + 50ms), "wait_idle_until times out while busy");
            g5.release();
            check(w.wait_idle_until(std::chrono::steady_clock::now() + 5s) && w.idle(), "wait_idle_until succeeds once idle");
        }
        // a SavedConversation through the real SSD tier, while the serve thread matches and takes by serial
        auto img = [](std::vector<int32_t> ids, uint8_t fill) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.gdn.assign(1 << 18, fill);
            s.cvec = true;
            return s;
        };
        const SessionFileIdentity id{31, 41};
        ConversationSpill sp;
        std::string err;
        check(sp.open(root, uint64_t(64) << 20, err), "a tier for the writer");
        {
            BackgroundWriter<SavedConversation> w([&](const SavedConversation& s) -> uint64_t {
                uint64_t serial = 0;
                std::string e;
                return sp.put(s, id, e, &serial) ? serial : 0;
            });
            for (int k = 0; k < 6; ++k) w.push(img({k, k + 1, k + 2}, (uint8_t) k));
            for (int k = 0; k < 200; ++k) {   // the serve thread matching while the writer puts
                const auto m = sp.best(std::vector<int32_t>{2, 3, 4, 9}, {}, true);
                if (m.tokens > 0) (void) sp.find(m.serial);   // (may be gone or not yet listed: it must only not crash or race)
            }
            w.wait_idle();
            auto done = w.take_done();
            check(done.size() == 6 && sp.size() == 6, "six written, six listed");
            const auto m = sp.best(std::vector<int32_t>{2, 3, 4, 9}, {}, true);
            check(m.tokens == 3, "the entry a prompt continues is found");
            const auto e = sp.find(m.serial);
            check(e && e->live.ids == std::vector<int32_t>({2, 3, 4}), "found by its serial");
            SavedConversation back;
            check(sp.take_serial(m.serial, id, {}, back, err) && back.live.gdn == std::vector<uint8_t>(1 << 18, 2) &&
                  !sp.find(m.serial) && sp.size() == 5, "taken by its serial, byte for byte; it leaves the list");
            check(!sp.take_serial(m.serial, id, {}, back, err) && !sp.drop_serial(m.serial), "a gone serial: nothing");
            check(sp.drop_serial(done[0].serial) && sp.size() == 4, "dropped by its serial");
            // a written image still in RAM: the prefix it gives, by the RAM cache's rule
            const auto p = conversation_image_prefix(done[5].item, std::vector<int32_t>{5, 6, 7, 1}, {}, true);
            check(p.first == 3 && p.second, "a held image's live prefix");
            check(conversation_image_prefix(done[5].item, std::vector<int32_t>{5, 6, 7}, {}, false).first == 0, "other steering: none");
        }
        sp.close();
    }
    {   // Persistent split: both host snapshots fit. Restart before RAM has to evict either one.
        auto split_img = [](std::vector<int32_t> ids, uint8_t fill) {
            SavedConversation s;
            s.live.ids = ids;
            s.live.gdn.assign(1 << 16, fill);
            s.cvec = true;
            ConversationCheckpoint c;
            c.ids = {ids[0]};
            s.checkpoints.push_back(c);
            s.layer_hi = 20;
            SavedConversation stage = s;
            stage.layer_lo = 20;
            stage.layer_hi = 40;
            stage.live.gdn.assign(1 << 16, (uint8_t) (fill + 1));
            s.stage_images.push_back(stage);
            return s;
        };
        const SessionFileIdentity id{11, 22}, other{11, 23};
        const auto dir = root / "split-restart";
        std::string err;
        ConversationSpill sp;
        size_t adopted = 0;
        auto start = [&] { return sp.open(dir, 64 << 20, err, nullptr, &id, &adopted) && sp.persistent(); };
        const auto a = split_img({1, 2, 3}, 5), b = split_img({7, 8, 9}, 9);   // (equal sizes: b's stages fit a's slots)
        check(start() && sp.put(a, id, err) && sp.put(b, id, err), "write the parked and live split histories");
        const auto folder = sp.dir();
        sp.close();
        check(start() && adopted == 2, "adopt both complete histories");
        SavedConversation back;
        auto entry_of = [&](const SavedConversation& s) {   // the first prompt after the restart: one token more
            auto prompt = s.live.ids;
            prompt.push_back(42);
            return sp.best(prompt, {}, s.cvec);
        };
        const SessionReadLimits open;
        const std::vector<SessionReadLimits> later(1);
        bool ram_short = false;
        auto resume = [&](const SavedConversation& s, const SessionReadLimits& first, const std::vector<SessionReadLimits>& rest) {
            const auto m = entry_of(s);
            return m.tokens == (int64_t) s.live.ids.size() && sp.take_serial(m.serial, id, first, back, err, &ram_short, &rest) &&
                   back.live.gdn == s.live.gdn && back.stage_images.size() == 1 &&
                   back.stage_images[0].live.gdn == s.stage_images[0].live.gdn && back.stage_images[0].layer_lo == 20 &&
                   back.checkpoints.size() == 1 && back.stage_images[0].checkpoints.size() == 1;
        };
        check(!sp.take_serial(entry_of(a).serial, id, open, back, err) && entry_of(a).tokens == 3,
              "a split read without per-stage limits is refused and kept");
        SessionReadLimits refuse;
        refuse.admit = [](uint64_t, std::string& w) { w = "short"; return false; };
        check(!resume(a, refuse, later) && ram_short && entry_of(a).tokens == 3, "RAM refusal for the group keeps it");
        check(!resume(a, open, std::vector<SessionReadLimits>(1, refuse)) && ram_short && entry_of(a).tokens == 3,
              "RAM refusal on the second stage keeps it");
        check(resume(a, open, later) && resume(b, open, later), "resume every stage after restart");
        sp.close();
        fs::remove(folder / "conv-1.s1.session", ec);
        check(start() && adopted == 1 && !fs::exists(folder / "conv-1.session") && resume(b, open, later),
              "skip an incomplete group and keep its intact neighbour");
        const auto c = split_img({4, 5, 6}, 3);
        check(sp.put(c, id, err), "write a third history");
        sp.close();
        fs::copy_file(folder / "conv-2.s1.session", folder / "conv-3.s1.session", fs::copy_options::overwrite_existing, ec);
        check(start() && adopted == 2 && !resume(c, open, later) && !ram_short && entry_of(c).tokens == 0 && resume(b, open, later),
              "a stage taken from another history is refused and dropped");
        auto files = [&] { return std::distance(fs::directory_iterator(folder), fs::directory_iterator{}); };
        const auto bytes = sp.bytes();
        const auto count = files();
        auto bad = split_img({1, 2}, 1);
        bad.stage_images[0].layer_lo = 21;
        check(!sp.put(bad, id, err) && sp.bytes() == bytes && files() == count, "inconsistent stage boundaries are not written");
        for (int at = 1; at <= 3; ++at) {   // stage 0, stage 1, the index
            int n = 0;
            SessionWriteOptions opt;
            opt.fault = [&](const char* step) { return std::string(step) == "rename" && ++n == at ? EIO : 0; };
            check(!sp.put(split_img({50, 51}, 7), id, err, nullptr, opt) && sp.bytes() == bytes && files() == count,
                  "a failed stage or index write leaves nothing and gives its budget back");
        }
        const auto b2 = split_img({7, 8, 9, 10}, 11);
        const size_t held = sp.size();
        check(sp.put(b2, id, err) && sp.size() == held && resume(b2, open, later), "a longer history replaces its prefix once published");
        sp.close();
        check(sp.open(dir, 64 << 20, err, nullptr, &other, &adopted) && !adopted, "another stage layout adopts nothing");
    }
    {   // --session-min-free-mib on every write: simulated free space, never a full disk
        constexpr uint64_t MiB = uint64_t(1) << 20, floor = 4096 * MiB;
        uint64_t avail = UINT64_MAX / 4;
        int queries = 0, fail_at = 0;   // fail_at: the n-th query of a write reports too little space (0: none)
        SessionWriteOptions opt;
        opt.min_free_bytes = floor;
        opt.free_space = [&](const std::string&, uint64_t& out) { out = ++queries == fail_at ? floor : avail; return true; };
        std::string err;
        for (const auto& [need, have, ok, what] : std::vector<std::tuple<uint64_t, uint64_t, bool, const char*>>{
                 {100, floor + 100, true, "exactly the floor left: written"}, {100, floor + 99, false, "a byte short: refused"},
                 {100, 50, false, "less than the file itself: refused"}}) {
            avail = have;
            check(session_space_ok("x", need, opt, err) == ok, what);
        }
        SessionWriteOptions off = opt;
        off.min_free_bytes = 0;
        queries = 0;
        check(session_space_ok("x", UINT64_MAX, off, err) && queries == 0, "floor 0: no check, no query");
        SessionWriteOptions blind = opt;
        blind.free_space = [](const std::string&, uint64_t&) { return false; };
        check(!session_space_ok("x", 1, blind, err) && err.find("cannot read") != std::string::npos, "a failed query refuses");
        const SessionFileIdentity id{31, 32};
        ConversationSpill sp;
        check(sp.open(root / "floor", 5 * MiB, err, nullptr, &id) && sp.persistent(), "floor: a persistent tier of 5 MiB");
        avail = UINT64_MAX / 4;
        check(sp.put(conv({1, 2}, 1), id, err, nullptr, opt) && sp.put(split2({5, 6}, 2), id, err, nullptr, opt), "floor: room: written");
        const auto folder = sp.dir();
        auto state = [&] {
            std::vector<std::string> names;
            for (const auto& f : fs::directory_iterator(folder)) names.push_back(f.path().filename().string());
            std::sort(names.begin(), names.end());
            return std::make_tuple(sp.size(), sp.bytes(), sp.budget().reserved, names);
        };
        auto intact = [&] {
            return sp.best(std::vector<int32_t>{1, 2, 0}, {}, true).tokens == 2 && sp.best(std::vector<int32_t>{5, 6, 0}, {}, true).tokens == 2;
        };
        const auto before = state();
        // external pressure alone: refused before any eviction (this one needs the LRU entry's room), nothing changes
        // (the 3 MiB one would need the LRU entry's room: a known refusal evicts nothing.  Later refusals use one that fits.)
        for (const auto& [at, n, what] : std::vector<std::tuple<int, size_t, const char*>>{
                 {1, 3 << 20, "space fell after startup: a single-stage write is refused, nothing evicted"},
                 {2, 1 << 20, "space fell before the file: refused, nothing left"},
                 {3, 1 << 20, "space fell before its index: refused, its file removed"}}) {
            queries = 0;
            fail_at = at;
            check(!sp.put(conv({9, 9, 9}, 3, n), id, err, nullptr, opt) && state() == before && intact(), what);
        }
        for (const auto& [at, what] : std::vector<std::pair<int, const char*>>{
                 {1, "split: space fell after startup: refused, nothing evicted"}, {2, "split: before stage 0: nothing left"},
                 {3, "split: before stage 1: stage 0 removed, nothing published"}, {4, "split: before the index: nothing published"}}) {
            queries = 0;
            fail_at = at;
            check(!sp.put(split2({5, 6, 7}, 4), id, err, nullptr, opt) && state() == before && intact(), what);
        }
        fail_at = 0;
        check(!sp.put(conv({1, 2}, 1), id, err, nullptr, blind) && state() == before && intact(), "a failed space query: refused, intact");
        SessionWriteOptions full = opt;
        full.fault = [](const char* step) { return std::string(step) == "file_flush" ? ENOSPC : 0; };   // (the flush: small files never fill a block)
        check(!sp.put(conv({1, 2, 3}, 5), id, err, nullptr, full) && state() == before && intact(), "ENOSPC: refused, nothing left");
        check(sp.put(split2({5, 6, 7}, 4), id, err, nullptr, opt) && sp.size() == 2 && sp.best(std::vector<int32_t>{5, 6, 7, 0}, {}, true).tokens == 3,
              "split: space came back: the retry replaces its prefix");
        // a longer single-stage snapshot that cannot fit beside its prefix: skipped, the prefix is kept
        check(!sp.put(conv({1, 2, 3}, 6, 3 << 20), id, err, nullptr, opt) && err.find("prefix is kept") != std::string::npos &&
              sp.best(std::vector<int32_t>{1, 2, 3, 0}, {}, true).tokens == 2, "tight cap: the prior snapshot stays");
        check(sp.put(conv({1, 2, 3}, 6), id, err, nullptr, opt) && sp.best(std::vector<int32_t>{1, 2, 3, 0}, {}, true).tokens == 3,
              "a retry that fits replaces the prefix once published");
        // writes in flight count: a second write during the first sees the first's reservation
        bool nested = false;
        int calls = 0;
        SessionWriteOptions outer = opt;
        outer.free_space = [&](const std::string&, uint64_t& out) {   // the 2nd query: the first's file write, reserved
            out = UINT64_MAX / 4;
            if (++calls == 2) {
                nested = true;
                SessionWriteOptions inner = opt;
                inner.free_space = [&](const std::string&, uint64_t& o) { o = floor + 2 * MiB + MiB / 2; return true; };
                check(!sp.put(conv({40}, 7, 1 << 10), id, err, nullptr, inner), "a write in flight takes its share of the free space");
            }
            return true;
        };
        check(sp.put(conv({41, 42}, 8), id, err, nullptr, outer) && nested, "the first write completes");
        sp.close();
        size_t adopted = 0;
        check(sp.open(root / "floor", 5 * MiB, err, nullptr, &id, &adopted) && adopted == sp.size() && sp.bytes() <= 5 * MiB,
              "restart: every published entry is adopted, charged with its index");
    }
    {   // --conversation-spill-ttl-s: a simulated clock, no waiting
        using ft = fs::file_time_type;
        const ft t0 = ft::clock::now();
        ft now = t0;
        auto at = [&](int s) { now = t0 + std::chrono::seconds(s); };
        auto clock = [&] { return now; };
        const SessionFileIdentity id{41, 42};
        std::string err;
        size_t adopted = 0;
        ConversationSpill sp;
        auto start = [&](int64_t ttl) { sp.close(); sp.set_ttl(ttl, clock); return sp.open(root / "ttl", 64 << 20, err, nullptr, &id, &adopted); };
        auto has = [&](std::vector<int32_t> ids) { ids.push_back(0); return sp.best(ids, {}, true).tokens > 0; };
        auto files = [&] { return std::distance(fs::directory_iterator(sp.dir()), fs::directory_iterator{}); };
        check(start(0) && sp.put(conv({1, 2}, 1, 1 << 16), id, err), "ttl off: written");
        at(400 * 86400);
        check(has({1, 2}) && sp.expire() == 0, "ttl off (the default): nothing ever expires");
        at(0);
        check(start(100) && adopted == 1 && sp.put(split2({3, 4}, 2), id, err) && sp.size() == 2, "ttl 100 s: a split entry beside it");
        at(99);
        check(has({1, 2}) && has({3, 4}), "99 s: both kept");
        SavedConversation back;
        SessionReadLimits busy;   // a read in flight while the clock passes the TTL: never expired under it
        size_t during = 0;
        busy.admit = [&](uint64_t, std::string&) { at(150); during = sp.expire(); return true; };
        check(sp.take_serial(sp.best(std::vector<int32_t>{1, 2, 0}, {}, true).serial, id, busy, back, err) && during == 1,
              "a read in flight is not expired (only the other, unread entry went meanwhile)");
        check(!has({3, 4}) && has({1, 2}) && sp.size() == 1, "at the TTL: the unread split entry goes, the one read back stays");
        check(files() == 3, "its index and every stage file went (left: .lock and the other's session and index)");
        const uint64_t bytes = sp.bytes();
        SessionReadLimits refuse;
        refuse.admit = [](uint64_t, std::string& w) { w = "short"; return false; };
        bool ram_short = false;
        at(200);
        check(!sp.take_serial(sp.best(std::vector<int32_t>{1, 2, 0}, {}, true).serial, id, refuse, back, err, &ram_short) && ram_short,
              "a refused read keeps the entry");
        at(249);
        check(has({1, 2}), "249 s: fresh since its last full read at 150");
        at(240);
        check(start(100) && adopted == 1 && sp.expired_at_start() == 0, "restart at 240: the read refreshed it on disk too");
        at(250);
        check(start(100) && adopted == 0 && sp.expired_at_start() == 1 && files() == 1, "restart at 250: removed before adoption");
        check(sp.bytes() == 0 && bytes > 0, "its budget went with it");
        check(sp.put(conv({5}, 3, 1 << 16), id, err), "a new snapshot is written");
        at(250 - 3600);
        check(has({5}) && sp.expire() == 0, "a clock that went back an hour: kept, its TTL starts over");
        at(250 - 3600 + 99);
        check(has({5}), "99 s after the rollback: kept");
        at(250 - 3600 + 100);
        check(!has({5}), "100 s after the rollback: expired");
        sp.close();
        // a start under the minimum cap: only what is past the TTL goes; the fresh entries stay for a later start
        at(0);
        check(start(100) && sp.put(conv({6}, 4, 1 << 16), id, err), "ttl and minimum: an entry written at 0");
        at(60);
        const SessionReadLimits any;   // (a full read stamps the simulated time on disk; a write stamps the real one)
        check(sp.put(conv({7}, 5, 1 << 16), id, err) && sp.size() == 2 &&
              sp.take_serial(sp.best(std::vector<int32_t>{7, 0}, {}, true).serial, id, any, back, err),
              "  ... and one written and read back in full at 60");
        sp.close();
        at(120);
        sp.set_ttl(100, clock);
        check(!sp.open(root / "ttl", 1 << 20, err, nullptr, &id, &adopted, {}, {}, 2 << 20) && sp.expired_at_start() == 1 &&
              err.find("1 saved conversation kept") != std::string::npos, "under the minimum at 120: the expired one went, one kept");
        sp.close();
        check(start(100) && adopted == 1 && has({7}) && !has({6}), "a later start adopts the fresh one");
        sp.close();
    }
    {   // SpillWriteGuard: the idle and stop writers' bookkeeping, driven as generate.cpp's spill_persist_one drives it
        const SessionFileIdentity id{51, 52};
        std::string err;
        size_t adopted = 0;
        ConversationSpill sp;
        // a persistent tier for 7 of 12 conversations of 1 MiB: an entry is charged its file and index (about 1 MiB), a
        // write reserves 1 MiB more for tables, so 6 entries and a write in flight fit in 8.5 MiB, 7 and one do not
        check(sp.open(root / "guard", (uint64_t(17) << 20) / 2, err, nullptr, &id, &adopted),
              "guard: persistent tier opened");
        std::vector<SavedConversation> ram;
        for (int c = 0; c < 12; ++c) ram.push_back(conv({1000 + c, 7}, (uint8_t) c));
        auto key = [](const SavedConversation& s) { return (uint64_t) s.live.ids[0] * 1000003ull + s.live.ids.size(); };
        SpillWriteGuard g;
        const auto on_tier = [&](uint64_t serial) { return sp.find(serial).has_value(); };
        uint64_t avail = UINT64_MAX / 2;
        SessionWriteOptions wo;
        wo.min_free_bytes = 1;
        wo.free_space = [&](const std::string&, uint64_t& out) { out = avail; return true; };
        std::vector<int> writes(12, 0);
        auto persist_one = [&]() -> bool {   // (spill_persist_one, without the copies and the logging)
            std::vector<uint64_t> keys;
            for (const auto& s : ram) keys.push_back(key(s));
            g.keep_only(keys);
            for (size_t i = 0; i < ram.size(); ++i) {
                if (g.skip(key(ram[i]), on_tier, sp.persistent())) continue;
                uint64_t serial = 0;
                SessionError kind = SessionError::none;
                if (sp.put(ram[i], id, err, &serial, wo, &kind)) {
                    g.written(key(ram[i]), serial);
                    ++writes[i];
                    return true;
                }
                g.refused(key(ram[i]), kind == SessionError::storage);
            }
            return false;
        };
        auto idle_period = [&] { g.next_period(); int n = 0; while (persist_one()) ++n; return n; };
        check(idle_period() == 12, "one pass writes each of the 12 once, however few the tier holds");
        check(std::count(writes.begin(), writes.end(), 1) == 12, "...no conversation twice (R2 rewrote 8 of them, never 4)");
        check(sp.size() == 7, "the tier keeps the last 7");
        check(idle_period() == 0 && idle_period() == 0 && idle_period() == 0, "then quiet for later idle periods");
        check(g.size() == 12, "bookkeeping: one state per parked conversation");
        ram[2].live.ids.push_back(9);   // a new turn: a new state
        check(idle_period() == 1 && writes[2] == 2, "a changed history is written again");
        check(g.size() == 12, "the old state was forgotten (bounded by what is parked)");
        ram.erase(ram.begin() + 11);
        idle_period();
        check(g.size() == 11, "a conversation that left RAM is forgotten");
        // short of disk space: refused, retried once space returns, not in the same period
        ram[5].live.ids.push_back(9);
        avail = 0;
        check(idle_period() == 0, "short of space: nothing written");
        SessionError kind = SessionError::none;
        uint64_t serial = 0;
        check(!sp.put(ram[5], id, err, &serial, wo, &kind) && kind == SessionError::storage, "the refusal says: disk space");
        {
            SessionWriteOptions some;   // a floor, and plenty of room
            some.min_free_bytes = 1;
            some.free_space = [](const std::string&, uint64_t& out) { out = uint64_t(1) << 40; return true; };
            SessionError k = SessionError::memory;   // (any value: a successful write sets none)
            check(sp.put(conv({9000}, 3), id, err, &serial, some, &k) && k == SessionError::none,
                  "a write that succeeds reports none (its index check included)");
            std::string w;
            k = SessionError::memory;
            check(session_space_ok("x", 1, some, w, &k) && k == SessionError::memory, "a passing space check leaves the kind alone");
        }
        avail = UINT64_MAX / 2;
        check(!persist_one(), "same period: not tried again");
        check(idle_period() == 1 && writes[5] == 2, "next period, with space back: written");
        // a refusal for another reason is not retried in that state
        ram[6].live.ids.push_back(9);
        ram[6].live.gdn.assign(64 << 20, 1);   // larger than the whole tier
        check(idle_period() == 0 && !sp.put(ram[6], id, err, &serial, wo, &kind) && kind == SessionError::none,
              "larger than the tier: refused, not for space");
        check(idle_period() == 0 && idle_period() == 0, "...and not retried in that state");
        ram[6] = conv({1006, 7, 9, 10}, 1);   // its next state, back to 1 MiB
        check(idle_period() == 1, "its next state is written");
        // a temporary tier: an entry gone from it may be written again (it was read back into RAM)
        SpillWriteGuard t;
        const auto none = [](uint64_t) { return false; };
        t.written(77, 1);
        check(!t.held(77, none, false) && !t.skip(77, none, false), "temporary tier: gone means eligible again");
        t.written(78, 2);
        check(!t.held(78, none, true) && t.skip(78, none, true), "persistent tier: gone means pushed out, not again");
        t.clear();
        check(t.size() == 0, "clear() forgets everything (#879)");
        sp.close();
    }
    {   // a persistent tier on a disk it filled: restart sizing from its own entries, and eviction credit before a write
        const SessionFileIdentity id{61, 62};
        std::string err;
        size_t adopted = 0;
        const uint64_t M = uint64_t(1) << 20, floor = 64 * M, disk = floor + 6 * M;   // 6 MiB above the floor in all
        const fs::path own = root / "full" / spill_detail::persist_name(id.model);   // (not sp.dir(): the sizer runs under the tier's lock)
        auto folder = [&](const ConversationSpill&) {   // what the tier's files take on the simulated disk
            uint64_t n = 0;
            std::error_code e2;
            for (fs::directory_iterator it(own, e2), end; !e2 && it != end; it.increment(e2))
                if (it->is_regular_file()) n += it->file_size();
            return n;
        };
        ConversationSpill sp;
        auto charge_sum = [](const ConversationSpill& t) {   // what the listed entries are charged
            uint64_t n = 0;
            for (uint64_t k = 1; k < 1000; ++k) if (const auto e = t.find(k)) n += e->charge();
            return n;
        };
        uint64_t pressure = 0;   // other programs' use of the disk
        SessionWriteOptions wo;
        wo.min_free_bytes = floor;
        wo.free_space = [&](const std::string&, uint64_t& out) {
            const uint64_t used = folder(sp) + pressure;
            out = used < disk ? disk - used : 0;
            return true;
        };
        uint64_t sized_from = UINT64_MAX;
        auto size = [&](uint64_t own) {   // as generate.cpp: min(configured 1 GiB, free + own - floor)
            sized_from = own;
            const uint64_t free_now = disk - folder(sp) - pressure;
            return std::min<uint64_t>(1024 * M, free_now + own > floor ? free_now + own - floor : 0);
        };
        auto start = [&] { sp.close(); return sp.open(root / "full", 6 * M, err, nullptr, &id, &adopted, {}, size); };
        check(start() && sp.cap() == 6 * M, "an empty folder: cap = free - floor");
        uint64_t serial = 0;
        SessionError kind = SessionError::none;
        for (int c = 0; c < 4; ++c) check(sp.put(conv({300 + c}, (uint8_t) c), id, err, &serial, wo, &kind), "filled while there is room");
        const size_t kept = sp.size();
        const uint64_t charged = sp.bytes();
        check(kept >= 2 && disk - folder(sp) < floor + 2 * M, "the disk is now near its floor");
        { std::ofstream junk(sp.dir() / "conv-99.session.tmp"); junk << "partial"; }   // a leftover is not owned data
        for (int r = 0; r < 3; ++r)
            check(start() && adopted == kept && sp.dropped_to_fit() == 0 && sized_from == charged,
                  "restart: sized from the validated own entries only, nothing dropped, the same each time");
        check(!fs::exists(sp.dir() / "conv-99.session.tmp"), "the leftover went at the first start");
        pressure = 3 * M;   // another program took disk space meanwhile
        check(start() && sp.dropped_to_fit() > 0 && sp.bytes() <= sp.cap(), "less space than before: the oldest go to fit");
        pressure = 0;
        check(start(), "restart with the space back");
        // eviction credit: once the tier fills the disk to its floor, each next write fits only by evicting for it
        bool all = true;
        for (int c = 0; c < 6; ++c) all = sp.put(conv({400 + c}, (uint8_t) c), id, err, &serial, wo, &kind) && all;
        check(all && disk - folder(sp) < floor + 2 * M, "a tier full at the floor still takes new writes (the cap evicts for them)");
        check(sp.size() <= 5 && disk - folder(sp) >= floor, "...the floor holds and the tier does not grow past the disk");
        check(sp.best(std::vector<int32_t>{405, 0}, {}, true).tokens > 0, "the newest is on the tier");
        // never the saved prefix: a longer snapshot that fits only by removing its own prefix is refused, the prefix kept
        const auto longer = conv({405, 1}, 9, 7 << 19);   // 3.5 MiB: fits the cap beside its prefix, not what eviction frees
        pressure = disk - floor - folder(sp);   // no room left: only eviction could make some
        const size_t n_before = sp.size();
        check(!sp.put(longer, id, err, &serial, wo, &kind) && kind == SessionError::storage && sp.size() == n_before,
              "short beyond what eviction frees: refused for space, nothing evicted (external pressure)");
        check(sp.best(std::vector<int32_t>{405, 1, 0}, {}, true).tokens > 0, "the prefix is still there");
        pressure = 0;
        // the recheck after eviction: space taken between the first check and the write refuses it cleanly
        int q = 0;
        auto real = wo.free_space;
        wo.free_space = [&](const std::string& p, uint64_t& out) {
            const bool ok = real(p, out);
            if (++q >= 2) out = 0;   // (after the first check: another program filled the disk)
            return ok;
        };
        const uint64_t used_before = sp.bytes();
        check(!sp.put(conv({500}, 5), id, err, &serial, wo, &kind) && kind == SessionError::storage,
              "space gone after eviction: refused for space");
        check(sp.bytes() <= used_before && sp.bytes() == charge_sum(sp), "the budget matches what is on the tier");
        wo.free_space = real;
        sp.close();
    }
    {   // A cap under the minimum (0, explicit, or computed after the own entries count) is no tier and deletes nothing
        const fs::path sub = root / "subminimum";
        const SessionFileIdentity id{41, 42};
        const uint64_t M = uint64_t(1) << 20, minimum = 3 * M;   // (the engine uses 64 MiB; scaled to these 1 MiB entries)
        std::string err;
        size_t adopted = 0;
        auto files = [&] {   // every file of the stable folder with its size (the lock aside)
            std::map<std::string, uint64_t> out;
            for (const auto& d : fs::recursive_directory_iterator(sub))
                if (d.is_regular_file() && d.path().filename() != ".lock") out[d.path().string()] = d.file_size();
            return out;
        };
        ConversationSpill sp;
        check(sp.open(sub, 8 * M, err, nullptr, &id, &adopted, {}, {}, minimum) && sp.persistent(), "subminimum: a tier of 8 MiB");
        for (int c = 0; c < 4; ++c) check(sp.put(conv({700 + c, 1}, (uint8_t) c), id, err), "subminimum: an entry written");
        const size_t saved = sp.size();
        sp.close();
        const auto before = files();
        check(saved == 4 && before.size() == 8, "subminimum: four entries (index and session file each) on the disk");
        auto refused = [&](uint64_t cap, std::function<uint64_t(uint64_t)> size, const char* what) {
            err.clear();
            adopted = 99;
            const bool opened = sp.open(sub, cap, err, nullptr, &id, &adopted, {}, size, minimum);
            check(!opened && !sp.enabled() && sp.size() == 0 && sp.dropped_to_fit() == 0, what);
            check(files() == before && err.find("under its") != std::string::npos && err.find("4 saved conversations kept") != std::string::npos,
                  "  ... and every file is still there, the log says why");
            sp.close();
        };
        refused(0, {}, "subminimum: cap 0: no tier");
        refused(2 * M, {}, "subminimum: an explicit cap under the minimum: no tier");
        refused(64 * M, [&](uint64_t) { return minimum - 1; }, "subminimum: a computed cap (after the own entries) under it: no tier");
        uint64_t own = 0;
        check(sp.open(sub, 64 * M, err, nullptr, &id, &adopted, {}, [&](uint64_t o) { own = o; return 8 * M; }, minimum) &&
              adopted == 4 && sp.dropped_to_fit() == 0 && files() == before && own > 4 * M,
              "subminimum: reopened with its budget restored: all four adopted, nothing lost");
        sp.close();
        check(sp.open(sub, 64 * M, err, nullptr, &id, &adopted, {}, [](uint64_t) { return minimum; }, minimum) &&
              sp.cap() == minimum && sp.dropped_to_fit() > 0 && adopted + sp.dropped_to_fit() == 4 && sp.bytes() <= sp.cap(),
              "subminimum: exactly the minimum is a tier: it opens, and the oldest go to fit (a valid reduction)");
        const size_t left = sp.size();
        sp.close();
        check(sp.open(sub, 64 * M, err, nullptr, &id, &adopted, {}, [](uint64_t) { return 8 * M; }, minimum) &&
              adopted == left && sp.dropped_to_fit() == 0, "subminimum: what the reduction kept is adopted again");
        sp.close();
        check(!sp.open(sub, 0, err, nullptr, &id, &adopted, {}, {}, minimum) && files().size() == 2 * left,
              "subminimum: and a later refused start keeps that too");
        sp.close();
    }
    {   // SessionWriteOptions::cancel (a graceful stop's end, 14 s after QUIT): a cancelled write publishes nothing
        const fs::path cdir = root / "cancel";
        const SessionFileIdentity id{51, 52};
        std::string err;
        size_t adopted = 0;
        auto names = [&] {   // every file name of the folder (the lock aside), temporary ones included
            std::set<std::string> out;
            for (const auto& d : fs::directory_iterator(cdir / spill_detail::persist_name(id.model)))
                if (d.path().filename() != ".lock") out.insert(d.path().filename().string());
            return out;
        };
        int calls = 0, at = 0, cancelled = 0, completed = 0;
        SessionWriteOptions wo;
        wo.cancel = [&] { return ++calls >= at; };
        for (int n = 1; n <= 40; ++n) {   // the n-th check stops it: from the first block to the publish, between stages, the index
            for (const bool split : {false, true}) {
                fs::remove_all(cdir, ec);
                ConversationSpill sp;   // a fresh tier with a saved prefix of each kind
                const bool ready = sp.open(cdir, 64 << 20, err, nullptr, &id, &adopted) &&
                                   sp.put(conv({60, 1}, 1, 3 << 20), id, err) && sp.put(split2({61, 1}, 2, 3 << 20), id, err);
                const auto before = names();
                const uint64_t bytes = sp.bytes();
                calls = 0; at = n;
                const auto longer = split ? split2({61, 1, 7}, 3, 3 << 20) : conv({60, 1, 7}, 3, 3 << 20);
                SessionError kind = SessionError::none;
                if (sp.put(longer, id, err, nullptr, wo, &kind)) {   // fewer checks than n: it completes
                    check(ready && calls < n && sp.size() == 2, "cancel: not asked to stop: written, replacing its prefix");
                    ++completed;
                    continue;
                }
                ++cancelled;
                check(ready && kind != SessionError::storage && err.find("cancelled") != std::string::npos &&
                      names() == before && sp.bytes() == bytes && sp.size() == 2,
                      split ? "cancel: a split write stops: no file of it left, its prefix and the budget unchanged"
                            : "cancel: a write stops: no file of it left, its prefix and the budget unchanged");
                sp.close();
                check(sp.open(cdir, 64 << 20, err, nullptr, &id, &adopted) && adopted == 2, "  ... and a restart adopts both prefixes");
                sp.close();
            }
        }
        check(cancelled > 4 && completed == 2 * 40 - cancelled && completed > 0, "cancel: every stopping point tried, then completion");
        fs::remove_all(cdir, ec);
    }
    {   // IR1: what a caller asks before a write (refuses_longer before a capture, needs_room before a stop write), the kind of
        // a failed write, and a future index stamp at adoption
        const SessionFileIdentity id{71, 72};
        std::string err;
        size_t adopted = 0;
        ConversationSpill sp;
        auto refuses = [&](std::vector<int32_t> ids) {
#ifdef STRATA_WITH_LOOP
            return sp.refuses_longer(ids, {}, true, 0, {});
#else
            return sp.refuses_longer(ids, {}, true, {});
#endif
        };
        // 3.9 MiB: a 2 MiB entry fits (with its 1 MiB of tables), but not a longer one of it beside it
        check(sp.open(root / "ir1", (uint64_t(39) << 20) / 10, err, nullptr, &id, &adopted) && sp.put(conv({80, 1}, 1, 2 << 20), id, err),
              "ir1: a 2 MiB prefix saved");
        check(refuses({80, 1, 2}), "ir1: a longer one cannot fit beside it: known before it is captured");
        check(!sp.put(conv({80, 1, 2}, 2, 2 << 20), id, err) && sp.size() == 1 && err.find("beside its saved prefix") != std::string::npos,
              "ir1:  ... and put refuses it, keeping the prefix (the tier's rule)");
        check(!refuses({81, 1, 2}) && !refuses({80}), "ir1: another conversation, or a shorter state: not refused in advance");
        check(sp.needs_room(2 << 20) && !sp.needs_room(1 << 10), "ir1: needs_room: what would evict first, what would not");
        sp.close();
        check(sp.open(root / "ir1b", 64 << 20, err, nullptr, &id, &adopted) && sp.put(conv({80, 1}, 1, 2 << 20), id, err) &&
              !refuses({80, 1, 2}) && sp.put(conv({80, 1, 2}, 2, 2 << 20), id, err) && sp.size() == 1,
              "ir1: room for both: not refused in advance, and the longer one replaces its prefix");
        check(!sp.needs_room(2 << 20), "ir1: a roomy tier: no eviction needed");
        SessionWriteOptions stop;
        stop.cancel = [] { return true; };
        SessionError kind = SessionError::none;
        check(!sp.put(conv({82, 1}, 3, 1 << 20), id, err, nullptr, stop, &kind) && kind == SessionError::io,
              "ir1: a cancelled (failed file operation) write reports io: tried again later, not refused for good");
        SpillWriteGuard g;
        g.refused(1, true);
        g.refused(2, false);
        const auto none = [](uint64_t) { return false; };
        check(g.skip(1, none, true) && g.skip(2, none, true), "ir1: guard: both skipped in this period");
        g.next_period();
        check(!g.skip(1, none, true) && g.skip(2, none, true), "ir1: guard: next period the retryable one again, the refused one not");
        sp.close();
        // an index stamped an hour ahead (a clock set back): its age starts at the first start, and stays started
        using ft = fs::file_time_type;
        const ft t0 = ft::clock::now();
        ft now = t0;
        auto clock = [&] { return now; };
        fs::path meta;
        for (const auto& d : fs::directory_iterator(root / "ir1b" / spill_detail::persist_name(id.model)))
            if (d.path().extension() == ".meta") meta = d.path();
        fs::last_write_time(meta, t0 + std::chrono::hours(1), ec);
        sp.set_ttl(100, clock);
        check(!meta.empty() && sp.open(root / "ir1b", 64 << 20, err, nullptr, &id, &adopted) && adopted == 1 &&
              fs::last_write_time(meta, ec) <= t0 + std::chrono::seconds(1), "ir1: a future stamp is restarted at adoption, on the disk too");
        sp.close();
        now = t0 + std::chrono::seconds(101);
        check(sp.open(root / "ir1b", 64 << 20, err, nullptr, &id, &adopted) && adopted == 0 && sp.expired_at_start() == 1,
              "ir1:  ... so a start past the TTL from then expires it (not restarted again)");
        sp.close();
    }
    for (const bool split : {false, true}) {   // the live conversation's entry in idle and stop passes over a tier smaller than
        // the parked set (single files, layer-split groups); driven as generate.cpp's spill_live and spill_persist_one drive it
        const SessionFileIdentity id{81, 82};
        const fs::path dir = root / (split ? "live-split" : "live");
        std::string err;
        size_t adopted = 0;
        auto img = [&](std::vector<int32_t> ids) {
            return split ? split2(std::move(ids), 1, size_t(1) << 19) : conv(std::move(ids), 1);
        };
        auto key = [](const SavedConversation& s) { uint64_t h = 7; for (const int32_t t : s.live.ids) h = h * 1000003u + (uint64_t) t; return h; };
        ConversationSpill sp;
        using ft = fs::file_time_type;
        ft now = ft::clock::now();
        sp.set_ttl(1000, [&] { return now; });
        auto open = [&] { return sp.open(dir, (uint64_t(17) << 20) / 2, err, nullptr, &id, &adopted) && sp.persistent(); };
        check(open(), "live: a persistent tier for 7 or 8 of 13");
        SavedConversation live = img({5000, 1});
        std::vector<SavedConversation> parked;
        for (int c = 0; c < 12; ++c) parked.push_back(img({6000 + c, 1}));
        SpillWriteGuard g;
        const auto on_tier = [&](uint64_t s) { return sp.find(s).has_value(); };
        const auto live_done = [&](uint64_t s) { return on_tier(s) || sp.expired(s); };
        int live_writes = 0, parked_writes = 0;
        auto write = [&](const SavedConversation& s, uint64_t keep, int& count) {
            uint64_t serial = 0;
            SessionError kind = SessionError::none;
            if (sp.put(s, id, err, &serial, {}, &kind, keep)) { g.written(key(s), serial); ++count; }
            else g.refused(key(s), kind == SessionError::storage || kind == SessionError::io);
        };
        auto pass = [&] {   // one idle period, or the stop: how many were written
            g.next_period();
            live_writes = parked_writes = 0;
            for (int step = 0; step < 100; ++step) {
                if (!g.skip(key(live), live_done, false)) { write(live, 0, live_writes); continue; }
                size_t i = 0;
                while (i < parked.size() && g.skip(key(parked[i]), on_tier, true)) ++i;
                if (i == parked.size()) break;
                write(parked[i], saved_version(sp, live), parked_writes);
            }
            return live_writes + parked_writes;
        };
        auto saved = [&](const SavedConversation& s) {   // tokens a prompt that continues `s` finds on the tier
            auto prompt = s.live.ids;
            prompt.push_back(-1);
            return sp.best(prompt, {}, true).tokens;
        };
        check(pass() == 13 && live_writes == 1 && parked_writes == 12, "live: one pass writes the live and each parked one once");
        check(saved(live) == 2, "live: the parked ones' writes did not push the live one out");
        check(sp.size() >= 7 && saved(parked[11]) == 2 && saved(parked[0]) == 0, "live: beside it the last written stay");
        check(pass() == 0 && pass() == 0 && saved(live) == 2, "live: then quiet, at stop too");
        for (int c = 0; c < 9; ++c) (void) sp.put(img({7000 + c, 1}), id, err);   // evictions from RAM, which keep nothing
        check(saved(live) == 0, "live: evictions from RAM pushed it out");
        check(pass() == 1 && live_writes == 1 && saved(live) == 2 && pass() == 0, "live: it is written again, once, and the pushed out parked ones are not");
        // the longer live state cannot be written: its shorter saved version is what a restart has, so that one is kept
        const SavedConversation shorter = live;
        live = img({5000, 1, 2});
        live.live.gdn.assign(size_t(16) << 20, 1);
        for (auto& p : parked) p.live.ids.push_back(2);
        if (split) for (auto& p : parked) p.stage_images[0].live.ids.push_back(2);
        if (split) live.stage_images[0].live.ids = live.live.ids;
        check(pass() == 12 && live_writes == 0 && saved(shorter) == 2, "live: larger than the tier: its shorter saved version survives the pass");
        live = img({5000, 1, 2});
        live.live.ids.push_back(3);
        if (split) live.stage_images[0].live.ids = live.live.ids;
        check(pass() == 1 && live_writes == 1 && saved(live) == 4 && sp.best(shorter.live.ids, {}, true).tokens == 0,
              "live: its next state fits and replaces the shorter one");
        sp.close();
        check(open() && adopted == sp.size() && saved(live) == 4, "live: a restart adopts it");
        // the age limit removes it for good in that state (it is not written again and again by an idle engine)
        SpillWriteGuard after;
        after.written(key(live), saved_version(sp, live));
        now += std::chrono::seconds(2000);
        const uint64_t old = saved_version(sp, live);
        check(old != 0 && sp.expire() > 0 && sp.expired(old) && !sp.find(old) && after.skip(key(live), live_done, false), "live: expired: not written again in that state");
        check(!after.held(key(live), on_tier, true), "live: ... but it is not on the tier");
        sp.close();
        // a shorter copy of the live conversation written after it (it was parked) is not the one to keep
        check(open(), "live: opened again");
        while (sp.size() > 0) sp.drop(0);
        uint64_t full = 0, part = 0;
        live = img({5000, 1, 2, 3});
        check(sp.put(live, id, err, &full) && sp.put(img({5000, 1}), id, err, &part) && part > full && saved_version(sp, live) == full,
              "live: the entry with the most tokens is the one kept, not the newest");
        check(saved_version(sp, img({5000, 1, 2, 3, 4})) == full && saved_version(sp, img({5000, 1})) == part && saved_version(sp, img({5000})) == 0,
              "live: ... by what the given state extends");
        sp.close();
        // what is marked as pushed out while parked is written once it is the live conversation
        SpillWriteGuard m;
        const auto none = [](uint64_t) { return false; };
        m.written(1, 1);
        check(m.skip(1, none, true) && !m.skip(1, none, false), "live: a parked conversation's mark does not hold for the live one");
        m.refused(2, false);
        check(m.skip(2, none, false), "live: a refusal does");
    }
    {   // put's keep_serial: no room beside the kept entry refuses the write before anything goes
        const SessionFileIdentity id{83, 84};
        std::string err;
        ConversationSpill sp;
        uint64_t kept = 0;
        SessionError kind = SessionError::io;
        check(sp.open(root / "keep", (uint64_t(11) << 20) / 2, err, nullptr, &id) && sp.put(conv({1}, 1, 3 << 20), id, err, &kept) &&
              sp.put(conv({2}, 1), id, err) && sp.size() == 2, "keep: a 3 MiB and a 1 MiB entry in 5.5 MiB");
        check(!sp.put(conv({3}, 1, 2 << 20), id, err, nullptr, {}, &kind, kept) && kind == SessionError::none && sp.size() == 2 &&
              err.find("live conversation") != std::string::npos, "keep: refused, and the other entry was not evicted for nothing");
        check(!sp.put(split2({3}, 1, 3 << 19), id, err, nullptr, {}, &kind, kept) && sp.size() == 2, "keep: a split group likewise");
        check(sp.put(conv({3}, 1), id, err, nullptr, {}, &kind, kept) && sp.find(kept) && sp.size() == 2, "keep: a smaller one evicts the other entry");
        uint64_t avail = uint64_t(64) << 20;   // the disk: only the kept entry's bytes could make room
        SessionWriteOptions wo;
        wo.min_free_bytes = avail;
        wo.free_space = [&](const std::string&, uint64_t& out) { out = avail; return true; };
        check(!sp.put(conv({4}, 1), id, err, nullptr, wo, &kind, kept) && kind == SessionError::storage && sp.size() == 2,
              "keep: its bytes are no credit for the disk floor");
        check(sp.put(conv({1, 9}, 1), id, err, nullptr, {}, &kind, kept) && !sp.find(kept), "keep: a longer version of it still replaces it");
        sp.close();
    }
    for (const bool split : {false, true}) {   // a snapshot written to the tier instead of parked (idle, stop, or RAM cannot take it):
        // the older copies in RAM go only once it is written (SupersededCopies, as generate.cpp's park_source uses it)
        const SessionFileIdentity id{85, 86};
        std::string err;
        ConversationSpill sp;
        check(sp.open(root / (split ? "aside-split" : "aside"), 64 << 20, err, nullptr, &id), "aside: a persistent tier");
        auto img = [&](std::vector<int32_t> ids, std::vector<std::vector<int32_t>> chain) {
            SavedConversation s = conv(std::move(ids), 1, 1 << 16);
            for (auto& c : chain) { s.checkpoints.emplace_back(); s.checkpoints.back().ids = std::move(c); }
            if (split) {
                SavedConversation stage = s;
                s.layer_hi = 20; stage.layer_lo = 20; stage.layer_hi = 40;
                s.stage_images.push_back(std::move(stage));
            }
            return s;
        };
        ConversationCache cache(8 << 20, 4);
        // `older` was parked with its reply as generated; the client re-rendered it: superseded through the checkpoints only
        const std::vector<int32_t> old_prompt = {1, 2, 3, 20, 900, 5};
        check(cache.put(img({1, 2, 3, 20, 900}, {{1, 2, 3}, {1, 2, 3, 20}})) && cache.put(img({500, 501}, {})), "aside: it and another conversation in RAM");
        const uint64_t serial = cache.serial_at(0), other = cache.serial_at(1);
        const size_t bytes = cache.bytes();
        const auto grown = img({1, 2, 3, 20, 30, 901}, {{1, 2, 3}, {1, 2, 3, 20}, {1, 2, 3, 20, 30}});
        SessionWriteOptions wo;
        wo.min_free_bytes = 1;
        uint64_t avail = 0;
        wo.free_space = [&](const std::string&, uint64_t& out) { out = avail; return true; };
        auto save = [&] {
            SupersededCopies older(cache);
            older.take(grown.live.ids, grown.live.imgs, grown.checkpoints, grown.cvec);
            check(older.size() == 1 && cache.size() == 1 && cache.bytes() < bytes, "aside: its budget is free for the snapshot");
            if (!sp.put(grown, id, err, nullptr, wo)) return false;
            return older.release() == 1;
        };
        auto intact = [&] {
            return cache.size() == 2 && cache.serial_at(0) == serial && cache.serial_at(1) == other && cache.bytes() == bytes &&
                   cache.superseded() == 0 && cache.best(old_prompt, {}, true).tokens == 5;
        };
        check(!save() && intact(), "aside: refused for disk space: the older copy is back in its place");
        avail = UINT64_MAX / 2;
        wo.fault = [](const char* step) { return std::string(step) == "rename" ? EIO : 0; };
        check(!save() && intact() && sp.size() == 0, "aside: failed at its last step: the same");
        wo.fault = {};
        check(save() && cache.size() == 1 && cache.serial_at(0) == other && cache.superseded() == 1 && sp.size() == 1, "aside: written: the older copy goes");
        {   // RAM short: beside them, only instead of them, or not at all - and in that case nothing is dropped
            ConversationCache c(8 << 20, 4);
            check(c.put(img({1, 2, 3, 20, 900}, {{1, 2, 3}, {1, 2, 3, 20}})), "aside: parked");
            const uint64_t b = c.bytes(), snapshot = b + 70, floor = 30, need = snapshot + floor, kept = c.serial_at(0);
            // as park_source: whether the capture is made; `back`: what their release gives back
            auto park = [&](uint64_t available, bool known, uint64_t back, bool stored, bool to_tier = false, bool takes = true) {
                SupersededCopies older(c);
                older.take(grown.live.ids, grown.live.imgs, grown.checkpoints, grown.cvec);
                check(older.bytes() == b, "aside: their bytes");
                const auto reading = [&] { return known ? std::optional<uint64_t>(available) : std::nullopt; };
                const bool fits = (known && available >= need) ||
                                  older.make_way(reading(), snapshot, floor, to_tier, [&] { return takes; }, [&](size_t n) {
                    check(n == 1 && older.size() == 0, "aside: released before the second reading");
                    available += back;
                    return reading();
                });
                if (fits && stored) older.release();
                return fits;
            };
            const auto back_in_place = [&] { return c.size() == 1 && c.serial_at(0) == kept; };
            const auto put_again = [&] { return c.put(img({1, 2, 3, 20, 900}, {{1, 2, 3}, {1, 2, 3, 20}})) && c.bytes() == b; };
            check(!park(need, false, b, true) && back_in_place(), "aside: RAM unknown: refused, and they are back");
            check(!park(99, true, b, true) && back_in_place(), "aside: a byte short even with theirs: refused, and they are back");
            check(!park(99, true, b, true, true) && back_in_place(), "aside: ... a write to the tier too: its floor counts before they go");
            check(!park(100, true, b, true, true, false) && back_in_place(), "aside: the tier would not take it: refused, and they are back");
            check(park(need, true, b, false) && back_in_place(), "aside: room for both, the write failed: they are back");
            check(!park(100, true, b - 1, true) && c.size() == 0, "aside: less came back than their bytes: the second reading refuses a park");
            check(put_again() && park(100, true, b, true) && c.size() == 0, "aside: just enough with theirs: they go before the capture");
            check(put_again() && park(100, true, b - floor, true, true) && c.size() == 0,
                  "aside: a write to the tier goes ahead while the second reading covers the snapshot");
            check(put_again() && !park(100, true, b - floor - 1, true, true) && c.size() == 0,
                  "aside: ... and not without room for the snapshot itself");
            SupersededCopies none(c);
            check(none.fits(need, need) && !none.fits(need - 1, need) && !none.fits(std::nullopt, 0), "aside: none: the plain reading decides");
        }
        // would_take: asked before their memory is given up for the write
        check(sp.would_take(grown, grown.bytes(), wo) && !sp.would_take(grown, uint64_t(65) << 20, wo), "aside: would_take: the tier's size");
        uint64_t beside = 0;
        const uint64_t whole = sp.cap() - (uint64_t(1) << 20) - 4096;   // (put() adds 1 MiB for the file's tables)
        check(sp.put(img({9000, 1}, {}), id, err, &beside) && sp.would_take(img({7777}, {}), whole, {}) &&
              !sp.would_take(img({7777}, {}), whole, {}, beside), "aside: would_take: room beside the entry the write keeps");
        avail = 1 << 16;
        check(!sp.would_take(grown, grown.bytes(), wo), "aside: would_take: the disk");
        sp.close();
        check(!sp.would_take(grown, 1, {}), "aside: would_take: no tier");
    }
    for (const bool split : {false, true})   // a write that throws (out of memory) leaves no file and no reservation
        for (const std::string step : {".session", ".meta"}) {
            const SessionFileIdentity id{87, 88};
            std::string err;
            ConversationSpill sp;
            check(sp.open(root / ("throws" + step + (split ? "-split" : "")), 64 << 20, err, nullptr, &id), "throws: a persistent tier");
            auto img = [&](std::vector<int32_t> ids) {
                SavedConversation s = conv(std::move(ids), 1, 1 << 16);
                if (split) {
                    SavedConversation stage = s;
                    s.layer_hi = 20; stage.layer_lo = 20; stage.layer_hi = 40;
                    s.stage_images.push_back(std::move(stage));
                }
                return s;
            };
            check(sp.put(img({1, 2}), id, err), "throws: a saved entry");
            const auto files = [&] { size_t n = 0; for (const auto& f : fs::directory_iterator(sp.dir())) { (void) f; ++n; } return n; };
            const size_t bytes = sp.bytes(), on_disk = files();
            const uint64_t rest = sp.cap() - bytes - (uint64_t(1) << 20) - 4096;   // (put() adds 1 MiB for the file's tables)
            check(sp.would_take(img({7}), rest, {}) && !sp.needs_room(rest), "throws: the rest of the tier is free");
            bool thrown = false;
            SessionWriteOptions wo;
            wo.min_free_bytes = 1;
            wo.free_space = [&](const std::string& p, uint64_t& out) {   // (asked for the session file, then for the index)
                if (p.size() > step.size() && p.compare(p.size() - step.size(), step.size(), step) == 0) { thrown = true; throw std::bad_alloc(); }
                out = UINT64_MAX / 2;
                return true;
            };
            bool ok = true, escaped = false;
            err.clear();
            try { ok = sp.put(img({1, 2, 3}), id, err, nullptr, wo); } catch (...) { escaped = true; }
            check(thrown && !escaped && !ok && !err.empty(), "throws: put() reports it");
            check(files() == on_disk, "throws: no file of it stays");
            check(sp.bytes() == bytes && !sp.needs_room(rest), "throws: its reservation is given back");
            check(sp.size() == 1 && sp.put(img({1, 2, 3}), id, err) && sp.size() == 1, "throws: the saved version stayed, and the next write replaces it");
        }
    for (const bool split : {false, true})   // out of memory at every allocation of a write in turn, once or from there on, while
        for (const bool all : {false, true}) {   // another write is in flight: only what the write itself reserved is given back
            const SessionFileIdentity id{89, 90};
            std::string err;
            ConversationSpill sp;
            check(sp.open(root / (std::string("memory") + (split ? "-split" : "") + (all ? "-all" : "")), 64 << 20, err, nullptr, &id),
                  "memory: a persistent tier");
            auto img = [&](std::vector<int32_t> ids) { return split ? split2(std::move(ids), 1, 1 << 10) : conv(std::move(ids), 1, 1 << 10); };
            const auto before = img({1, 2}), grown = img({1, 2, 3});
            const auto files = [&] { size_t n = 0; for (const auto& f : fs::directory_iterator(sp.dir())) { (void) f; ++n; } return n; };
            const auto room = [&] {   // the largest image the tier takes without evicting: what is neither used nor reserved
                uint64_t lo = 0, hi = sp.cap();
                while (lo < hi) { const uint64_t mid = lo + (hi - lo + 1) / 2; if (sp.needs_room(mid)) hi = mid - 1; else lo = mid; }
                return lo;
            };
            SessionWriteOptions quick;
            quick.durable = false;
            size_t steps = 0, refused = 0, done = 0, bad_files = 0, bad_room = 0, bad_entry = 0;
            bool ended = false, swept = false;
            const auto sweep = [&] {
                const size_t none = files();
                const uint64_t free = room();
                for (; !ended && steps < 5000; ++steps) {
                    std::string e;
                    if (!sp.put(before, id, e, nullptr, quick)) break;
                    const size_t one = files();
                    bool ok = false;
                    alloc_failed = false; fail_all = all; fail_after = (long) steps;
                    try { ok = sp.put(grown, id, e, nullptr, quick); } catch (...) {}   // (with no memory at all the message cannot be made)
                    fail_after = -1;
                    ended = !alloc_failed;
                    if (ended && !ok) break;
                    ++(ok ? done : refused);
                    const size_t n = sp.size();
                    if (ok ? n == 0 || sp.entry(n - 1).live.ids != grown.live.ids : n != 1 || sp.entry(0).live.ids != before.live.ids) ++bad_entry;
                    if (!ok && files() != one) ++bad_files;
                    if (room() + sp.bytes() != free) ++bad_room;
                    while (sp.size() > 0) sp.drop(0);
                    if (files() != none) ++bad_files;
                    if (bad_files || bad_room || bad_entry) break;
                }
            };
            SessionWriteOptions wo;
            wo.min_free_bytes = 1;
            wo.free_space = [&](const std::string& p, uint64_t& out) {   // (asked for the session file: the outer write is reserved)
                if (!swept && p.size() > 8 && p.compare(p.size() - 8, 8, ".session") == 0) { swept = true; sweep(); }
                out = UINT64_MAX / 2;
                return true;
            };
            check(sp.put(conv({9000}, 1), id, err, nullptr, wo) && swept, "memory: the other write ends well");
            check(ended && refused > 0 && done > 1, split ? "memory: split: every allocation failed once, also after the entry was listed"
                                                          : "memory: every allocation failed once, also after the entry was listed");
            check(bad_entry == 0, split ? "memory: split: true with the new entry, else the saved version stays"
                                        : "memory: true with the new entry, else the saved version stays");
            check(bad_files == 0, split ? "memory: split: no file stays" : "memory: no file stays");
            check(bad_room == 0, split ? "memory: split: the write's own reservation goes, once" : "memory: the write's own reservation goes, once");
            if (bad_files || bad_room || bad_entry || !ended)
                std::fprintf(stderr, "memory: split %d, all %d, allocation %zu: refused %zu, done %zu\n", split, all, steps, refused, done);
        }
    fs::remove_all(root, ec);
    std::printf("conversation_spill_test: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
