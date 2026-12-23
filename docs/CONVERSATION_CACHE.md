# Conversation cache: RAM, SSD tier and restarts

For operators of `server.py` serves. It covers what the engine keeps of a conversation between requests, where it is kept, how
much space that takes, what survives a restart, and how to check each step in the engine log. All flags are engine arguments: put
them in the config's `"args"` list or on the engine command line. The reference table is in [DETAILS.md](DETAILS.md#conversation-cache);
layer splits are in [MULTI_GPU.md](MULTI_GPU.md).

## What is kept, and where

| Tier | Holds | Lives | Default |
|---|---|---|---|
| RAM cache | parked conversations (state + tokens), at most `--conversation-cache-slots` | host RAM, `--conversation-cache-mib` | on, sized from free RAM |
| SSD tier, temporary | conversations the RAM cache evicts or cannot hold | `<root>/<pid>-<hex>/`, removed when the engine ends | on when a root exists |
| SSD tier, persistent | the same, plus idle and stop writes, kept across restarts | `<root>/fp-<model fingerprint>/` | off (`--conversation-spill-persist`) |

`<root>` is `--conversation-spill-dir`, else `<data>/conversation-spill` when `--pack` sits in `<data>/packs/<tag>`; with neither the
SSD tier is off and the log says `no SSD tier: no data folder ...`.

The files hold engine state and token ids, not chat text, but that state is **not encrypted** and can be large (about 1.2 GB per
63K tokens on a 35B model). Use a private directory owned by the user that runs the engine (the engine creates it with mode 0700
and its files 0600 on Linux) and keep it out of backups you share.

**Clients keep their own history.** A cached conversation saves prefill time, nothing more: the client still sends the full
prompt. A miss (evicted, expired, another model, a restart without persistence) only means the prompt is read again.

## Controls

| Flag | Unit, range | Default (omitted) | `0` | Notes |
|---|---|---|---|---|
| `--conversation-cache-mib N` | MiB, ≥ 0 | 40% of the RAM above `--conversation-cache-min-free-mib` once the model is loaded, at most 8192, in steps of 256; off under 1024 | RAM cache off | Large-RAM hosts usually set it. |
| `--conversation-cache-slots N` | count, 0–2³¹ | 4 | none parked | Each slot holds one conversation. |
| `--conversation-cache-min-tokens N` | tokens | 0 (park all) | park all | Keeps short side requests from evicting long ones. |
| `--conversation-cache-min-free-mib N` | MiB | 2560 | no floor | RAM floor: parking is skipped when less than the snapshot plus this is available. |
| `--memory-limit-mib N` | MiB | none | none | The container's RAM limit, when the engine cannot see it. |
| `--conversation-spill-dir DIR` | path | `<data>/conversation-spill` | — | The SSD tier's root (see above). |
| `--conversation-spill-mib N` | MiB, ≥ 0 | min(32 GiB, a quarter of the free disk) | SSD tier off | Never more than the free space above `--session-min-free-mib`; under 64 MiB the tier is off (`no SSD tier: the disk is full`, or with persistence `no SSD tier: the SSD tier would have N MiB, under its 64 MiB minimum (K saved conversations kept on the disk)`). |
| `--session-min-free-mib N` | MiB | 4096 | no disk check | Disk floor for session SAVE files **and** every SSD-tier write (below). |
| `--conversation-spill-persist` | switch | off | — | Persistent tier. Required for layer splits. |
| `--conversation-spill-idle-s N` | seconds, 0–2³¹ | 20 | no idle writes | With persistence: after N s without a request, one conversation is written per quiet period. |
| `--conversation-spill-ttl-s N` | seconds, ≥ 0 | 0 | never | With persistence only (without it the engine refuses to start). See [Age limit](#age-limit-opt-in). |

Built in, **not** flags: a graceful stop starts its writes only within the first **12 s** after QUIT, and `server.py` waits **20 s**
for the engine to exit before it terminates it (then 5 s, then a kill). `server.py --shutdown-timeout S` (0–300) only drains running
requests before that stop; it does not lengthen either deadline.

Values are integers; a negative, fractional or out-of-range value stops the engine at start with `<flag> needs a nonnegative integer
within range`.

## What changes with this release

Before, a layer-split serve (`--layer-split`) had no SSD tier at all: every restart read every conversation from token 0. Now, with
`--conversation-spill-persist`:

- **Layer splits qualify.** A split conversation is written as one session file per stage plus an index (`conv-N.session`,
  `conv-N.s1.session`, …, `conv-N.meta`). The index is published last; a group missing a stage or its index is never read.
  The folder is bound to the layout: another `--layer-split`, draft placement or any identity setting adopts nothing.
- **Finished batch slots qualify at a graceful stop** (`--batch`): a slot whose last request completed and which RAM does not
  already hold is written, unless it is still active, partial, waiting on another slot, marked unusable, or holds pictures.
- **Disk floor on every write.** The existing `--session-min-free-mib` (unchanged default 4096) now also applies to each SSD
  write, not only to the start's size cap, and a valid entry that no longer fits a smaller cap is dropped (oldest first, logged)
  instead of being taken for a leftover. No new flag.
- **One pass of idle writes.** The idle writer writes each parked conversation once per state. One that a full persistent
  tier pushes out is not written again until its conversation changes, so a tier smaller than the RAM cache keeps the most
  recently written ones instead of rewriting the same few at every quiet period. A write that was refused for disk space or
  failed in a file operation is tried again in the next quiet period (after a request) and at stop.
- **The live conversation keeps its entry.** It is written first; the idle and stop writes of the other conversations never push
  its entry out (nor its shorter saved version, while the longer one could not be written). An eviction from RAM during a
  request still can; it is then written again at the next idle or stop write. With a tier that has room for little more than
  the live conversation, parked ones are therefore not written.
- **An older copy in RAM goes after the write, not before.** A snapshot written to the persistent tier instead of being
  parked (at idle, at stop, or because RAM cannot take it) used to drop the conversation's older copy first; now the copy
  stays when the write is refused or fails, and a park that RAM takes drops it only once the new one is parked. Exception:
  when RAM is too short to hold both, the older copy goes right before the new one is captured, and for a write to the tier
  only if the tier's size, the disk and the stop's time limit allow it at that moment. Then a failed capture or a file error
  loses both. So does a system that gives back too little of the older copy's memory: the engine reads the free RAM again and
  rather drops the snapshot than runs the system out of memory (the log says so). This applies to every park with
  `--conversation-spill-persist`: when RAM has room for both, both are held until the new one is stored, so the peak is
  higher by the older copy than before.

Still best effort, by design:

- Writes happen at idle and at a graceful stop. A layer split does **not** write RAM evictions or snapshots that are too large
  for RAM; those are dropped as before. A crash or kill writes nothing new.
- The 12 s stop window bounds when writes *start*. Long histories on a slow disk will not all fit; the idle writes are what cover
  them, so give the engine idle time before a planned stop. Both stop limits count from a QUIT that ends the serve at once -
  one that finds the engine idle (or in an idle write), or the server's own STOP, QUIT: writes start only within the
  first 12 s (an idle write that was running when QUIT came finishes first and uses up part of them), and a write still running
  at 14 s - that idle write, or the last stop write - is cancelled: nothing of it is published, its previous version (if any)
  stays, and it removes its own temporary file, so the engine normally exits before the server's 20 s wait runs out. A
  cancelled write is lost for this stop, even one that would have finished before 20 s; the log shows it as a failed write
  with `cancelled`. The cancel is checked between blocks: a write blocked on a slow disk, or a slow exit, can still run into
  the 20 s kill, which can leave a temporary file that the next start removes.
  A QUIT, or the end of input, that waits behind queued requests (input piped from a script) starts no clock: the stop
  gets its 12 s from when the last request is done, and nothing is cancelled, as before.
- A split's SSD read that is short of RAM moves out only parked conversations already on the SSD tier; when the oldest is
  not, the read is refused for RAM (the prompt is read again) and the parked conversations stay for the next idle or stop
  write. The log line says how many left RAM, were written, were already on the SSD tier and were dropped.
- A tier too small for a history and its shorter saved version together keeps the shorter one.

## Enable, verify, disable, roll back

Minimal engine arguments (placeholders in `<>`):

```sh
strata --serve ... --layer-split auto --conversation-spill-persist \
  --conversation-spill-dir <private dir on an SSD> --conversation-spill-mib 32768 --session-min-free-mib 4096
```

The same in a `server.py` config:

```json
{
  "exe": "<build>/strata",
  "args": ["--pack", "<pack dir>", "--layer-split", "auto",
           "--conversation-spill-persist", "--conversation-spill-dir", "<private dir on an SSD>",
           "--conversation-spill-mib", "32768", "--session-min-free-mib", "4096"],
  "cwd": ".",
  "tokenizer": "<pack dir>/tokenizer",
  "model_name": "<model>",
  "host": "127.0.0.1",
  "port": 8080
}
```

Verify in the engine log (`strata serve: conversation cache:` lines):

| You want to see | Line |
|---|---|
| the tier and what the last run left | `SSD tier in <dir>, up to N MiB, kept across restarts: K conversations adopted from the last run, M MiB` (`, D oldest dropped to fit the smaller tier` when the start found less room) |
| a write (`<why>`: `idle`, `stop`, `direct`, `evicted from RAM, written in the background`, `the RAM floor after the capture`) | `spilled N tokens to the SSD tier (<why>) in T ms; on SSD K, M MiB` |
| what the stop wrote | `... (the live conversation, stop) written ...`, `... from slot S written ...`, `P parked conversations written to the SSD tier at stop in T s (U s after QUIT)` (`(no QUIT clock: ...)` when the QUIT waited behind queued input) |
| a refused or failed write | `could not spill N tokens to the SSD tier (why): <reason>` |
| real reuse after a restart | `read N tokens back from the SSD tier ...`, then `strata serve: prompt L tokens = R reused + X read` with R close to N |

A missing `... written to the SSD tier at stop` summary after QUIT means the engine was ended before its stop writes finished.
Leftovers of such an interrupted write (a stage file without index, a hidden `.conv-*.tmp`) are removed at the **next start that
opens the folder for itself**; until then they take space. A start that cannot open the tier (disk full, the folder held by another
engine) leaves them in place.

Disable: remove `--conversation-spill-persist`. The next start uses a temporary per-process folder and leaves `fp-*` untouched, so
adding the flag back adopts it again. Roll back to an older release: it does not read split groups and removes them as leftovers;
single-GPU entries stay readable. To delete everything, stop the engine and remove `<root>/fp-*`; never remove files of a running
engine.

## Age limit (opt-in)

`--conversation-spill-ttl-s N` removes a persistent entry once it was neither written nor read back **in full** for N seconds,
for example `604800` (7 days) on a disk you do not want to keep week-old conversations on. Off by default: without it entries
go only for the cap, the disk floor or a longer version of the same conversation.

- The clock is the entry's index file time: set when the entry is published and again after a successful full read. A start,
  a match that was not read, a read refused for RAM or a failed read does not renew it, so an entry renewed on disk is still
  renewed after a restart.
- It applies at the next start that opens the folder (before adoption), before each request is matched (in memory, no directory
  scan), and when the engine falls idle. An idle engine that gets no request does not wake up for it, so removal can come later
  than N; it never comes earlier.
- Only this engine's own entries expire: never one being read, never a write in flight, never another replica's (peer) entries,
  never RAM-parked conversations. A conversation still parked in RAM, or the live one, whose SSD copy expired is not written
  again until it changes; a new turn writes a new snapshot as usual.
- A clock set back (an entry dated in the future) restarts that entry's age instead of removing it.
- It does not replace the cap or the disk floor; both stay in force.

The start line shows it: `..., TTL 604800 s (K expired)`.

## Sizing

The SSD budget is separate from the RAM budget: RAM decides what stays parked, the SSD tier what survives eviction and restarts.
The tier's cap at start is

```
cap = min(--conversation-spill-mib, free space - --session-min-free-mib)      (omitted: min(32 GiB, free/4, free - floor))
```

where a persistent tier counts the entries it adopts from its own folder (complete, checked, held by this engine alone) as free
space: they are disk it already has, so a tier that filled the disk down to the floor keeps them at the next start. Leftover and
partial files are removed first and not counted, nor are other replicas' or other models' folders.

Every write first checks that the rest of its entry, the other writes in flight and the floor still fit, counting what the
cap's own eviction would free for it (the least recently used entries, never the shorter saved version of the same conversation);
after that eviction the real free space is checked again for each file before it is written. So the floor holds when other
programs fill the disk later, and a full tier keeps taking new conversations by replacing old ones. That is a check, not a reservation: a program writing at the same moment can still fill the
disk. The failed write then removes its own files and the conversation's shorter saved version stays, but entries that the cap
had already evicted for it are gone.

Peak space: a longer version of a saved conversation is written **beside** its shorter one, which goes only once the new one is
published. Budget at least one largest history on top of what you want kept.

- **Shared system disk.** The default floor is 4096 MiB; a system disk shared with other programs may need more. For example
  `--session-min-free-mib 15360` keeps 15 GiB free: with 35 GiB free at start and `--conversation-spill-mib 32768`, the tier
  gets 20 GiB (35 - 15). When **other programs** fill the disk later, writes the tier cannot make room for are skipped; at the
  next start the cap is smaller and the oldest entries are dropped to fit (counted in the start line). The tier's own saved
  entries count as room it already has, so a tier that filled the disk to the floor keeps its size across a restart.
- **Too little room for any tier.** When the final cap would be under 64 MiB (an explicit small `--conversation-spill-mib`, or
  a disk that other programs filled), the tier stays off for that run and **evicts none of its saved conversations**: they
  stay in `fp-<fingerprint>/` and a later start with more room adopts them. The cap is only known once the folder is read,
  so that start still does the cleanup every start does first: leftovers of interrupted writes, the folders of other models,
  and entries this model's current layout or settings cannot use are removed (with an [age limit](#age-limit-opt-in), so are
  entries past it). `--conversation-spill-mib 0` turns the tier off without opening the folder.
- **Dedicated volume.** Set `--conversation-spill-mib` to the volume's size minus a small floor (for example 1024), so the cap
  and not the floor decides.
- **RAM larger than the SSD budget.** Fine: at most the cap is written; the oldest entries make room.

Several engines: a second engine of the same model on the same root gets a temporary folder (the persistent one is held). A
persistent start **removes the `fp-*` folders of other models and settings** that no running engine holds; give each model its
own `--conversation-spill-dir` if you switch models and want to keep both.

## Tests

The behaviour above is covered by `engine/src/core/conversation_spill_test.cpp` (adoption, partial groups, layout changes,
replacement, disk floor with simulated free space, ENOSPC, retry, the live conversation's entry, older copies kept on a refused write) and `conversation_file_test.cpp`; they build with
the engine's CPU tests (`ctest -R conversation`).
