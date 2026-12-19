# Full-resolution loading in The Mire of Miss Audacity

Steam Deck study, 19 December 2026 · Ren’Py fork `5dbcee9ce` · Mire `960ccbf`

**Keep the existing lossless RLZ4 decoder for latency-sensitive assets. Start work earlier on one likely
destination, release stale background predictions, and profile its first draw before expanding conversion.**
A faster decoder helps large 2D images and reduces some 3D stalls. Waterfront still took about three seconds
to finish loading 84 textures from a cold start with either format. With a two-second head start, both
formats could have all 84 ready by the time the scene was requested.

## Implementation follow-up

The fork and the adjacent Mire project now use lossless runtime copies under the original image names.
See `docs/gltf_performance_testing.md` in Mire for the preparation and verification commands. The study
below records the earlier baselines. The new runs used the same Deck and offscreen GL2.

* The engine verified identical pixels, dimensions and opacity on 1,317 shared QOIs and 26 PNG/WebP
  images. Two single-threaded passes took 38.97 s and 36.15 s for the originals, compared with
  18.08 s and 15.29 s for RLZ4. The verifier reads source bytes for hashing first, so these times
  include warm file data. They measure reading and decoding, excluding GPU uploads.
* With no head start at 720p, Waterfront took 3.52 s to upload all 84 day textures. After the night
  switch the cache accounted for 3,781 MiB. RG8 reduced that estimate by 248 MiB across cached maps.
* With two seconds of prediction, all 84 inputs were ready at the first check in separate 720p and 4K
  runs. First draws still took 144 ms and 238 ms respectively. The 4K night switch without advance
  prediction took 4.81 s to finish uploading. These individual runs do not establish hitch-free play.
  The 4K day view had a 19.93 ms p95 frame interval after loading. No mandatory delay was added.
  Battle frames retain their existing QOI resolution. [Per-run timings](runtime.csv) include the
  day return and second camera. Blank cells indicate measurements added after the first replay.

The runtime checks the decoded pixels of each linear raw texture before selecting RG8. The texture stays
RGBA on unsupported renderers or if a single pixel needs blue or transparency. Scenes keep their GLBs and
texture URIs. Map and story prediction use the active set, and readiness checks include the upload flags.

The offscreen implementation checks used six Mire test runs, four Waterfront replays including one
diagnostic, two small archive runs, three Mire lints including a baseline, one engine testcase run and
one engine lint. The final runs passed 12 Mire and 14 engine cases. The game lint matched the original
checkout after allowing for the timestamp and shifted line number. Engine lint still flagged existing
fixtures. The full Windows SDK and player-facing transitions remain untested.

## What to use

| Asset | First choice | Why |
| --- | --- | --- |
| Large 2D backgrounds, layered characters and frequently used full-screen effects | Offline RLZ4 with LZ4-HC level 12, decoded ahead of use | Large CPU savings, particularly on PNG and WebP. Budget extra disk space per asset. |
| Existing battle animation frames | Keep the QOI path for now. Predict the selected effect earlier. | Only 0.40 ms average CPU saving per sampled frame from switching to RLZ4. Reassess at authored size. |
| Large 3D baked textures | Keep verified QOI as the baseline. Use an RLZ4 build overlay where measured stalls improve. | Faster decoding and shorter worst cold draw gaps, with similar time to finish all uploads. |
| Packed linear lighting maps with constant B = 0 and A = 255 | Prototype two-channel RG8 on the GPU with an RGBA fallback | Preserves both varying channels and all texels. Saves about 247 MiB for Waterfront day and night. |
| Small or rarely shown art | Leave existing lossless assets alone | No evidence that converting the entire game justifies the disk and compatibility costs. |

Mire’s December 18–19 trial in `../tmoma/docs/gltf_performance_testing.md` requires pixel losslessness.
That excludes BC1/BC7 and other lossy transcodes. [KTX 2](https://registry.khronos.org/KTX/specs/2.0/ktxspec.v2.html)
can store uncompressed texels or losslessly supercompress data. This fork’s
[`load_ktx2`](../../renpy/display/im.py#L1582) only accepts BC1/BC7 payloads. Wrapping those in Zstandard
cannot restore discarded pixels. Keep authored masters and avoid changes to geometry, UVs or mip quality.

## Why Waterfront still hitches

Mire’s `game/plugins/gltf_loading.rpy` checks for an imported model and a cache entry with a texture object
for each mesh uniform. That object can still be queued. The extended probe also walks
[`Cache._texture_loaded`](../../renpy/display/im.py#L433) for every distinct required texture.
[The upload worker](../../renpy/gl2/gl2texture.pyx#L821) hands work back through a GL fence. A loaded flag
means the engine can use the texture. It cannot establish GPU completion, a finished progressive reveal,
or the time a player saw the frame.

### Cold loading and scene changes

These are medians of three runs per format on a 1280×720 drawable, using full-size textures with the
startup background prediction removed. Timings share the start of `prepare_gltf_background`.
The final column is the median of the largest draw interval in each loading window.

| Scene | Format | Cache check | Loaded at check | All 84 loaded | Largest gap |
| --- | --- | ---: | ---: | ---: | ---: |
| Cold day | QOI | 1,668 ms | 48 | 3,009 ms | 231 ms |
| Cold day | RLZ4 | 1,209 ms | 38 | 3,011 ms | 64 ms |
| Switch to night | QOI | 978 ms | 63 | 1,880 ms | 36 ms |
| Switch to night | RLZ4 | 780 ms | 49 | 2,132 ms | 33 ms |
| Return to day | QOI | 1.7 ms | 84 | 2.3 ms | 15 ms |
| Return to day | RLZ4 | 1.8 ms | 84 | 2.3 ms | 14 ms |

RLZ4 reached the cold cache check 459 ms sooner. Most of that advantage had disappeared by the last
upload. The night result even went the other way. Three runs cannot establish a reliable ranking for
small differences or rare stalls. [Per-run timings and cache snapshots](waterfront.csv)

The captures themselves varied between repeats of the same format. In the six cold-day pairs comparing
runs within a format, 5,921 to 64,461 of 921,600 pixels differed. All nine QOI-versus-RLZ4 pairs also
differed. These time-dependent captures cannot establish final-frame parity. Lock animation time, crowd
state and the progressive reveal before running a visual regression comparison.

### Prediction and the first draw

The probe started prediction and import for just the day models during a static interval, then timed the
remaining work. This measures how much existing dialogue or travel time might hide. **Do not add a mandatory
two-second pause.** The 0.8 s trial approximates the duration of the Deck departure transition. A live
dissolve can consume more resources.

| Requested head start | RLZ4 runs | Median loaded at check | Median remaining to all 84 | First draw after request |
| --- | ---: | ---: | ---: | ---: |
| None | 3 | 38 | 3,011 ms | Unrecorded |
| 0.8 s | 3 | 57 | 1,226 ms | 225–282 ms |
| 2 s | 5 | 84 | 5.46 ms | 57–81 ms in 3 recorded runs |

All five long predictions had 84 loaded by the first check. The 5.46 ms measures preparation and checking
after that overlap. It does not measure the cost of loading the set. One separate QOI replay with the
same head start also reached all 84 in 5.12 ms. A first draw can show partial materials.

**Native 4K is the harder target.** One 3840×2160 cold RLZ4 run reached its first draw at 579 ms and
all 84 flags at 3.95 s. With two seconds of prediction, a separate run reached those flags in 4.7 ms,
yet the first draw took 261 ms. Even the stationary cold run’s subsequent p95 draw interval was 20.8 ms,
above a 60 Hz budget of 16.67 ms. These are engine timestamps on an offscreen drawable.

Two more instrumented RLZ4 replays with a two-second lead timed the first call to
[`Interface.draw_screen`](../../renpy/display/core.py#L1443). One sample per cell gives a profiling lead.

| Drawable and view | Request to render tree start | Build tree | Tree ready to frame timestamp | Total |
| --- | ---: | ---: | ---: | ---: |
| 720p first view | 7.7 ms | 3.9 ms | 84.2 ms | 95.8 ms |
| 720p second camera | 6.8 ms | 5.3 ms | 3.1 ms | 15.2 ms |
| 4K first view | 6.9 ms | 3.6 ms | 160.3 ms | 170.9 ms |
| 4K second camera | 5.2 ms | 5.2 ms | 4.2 ms | 14.6 ms |

Most of the first-view delay occurred inside the [graphics path](../../renpy/gl2/gl2draw.pyx#L1593),
which loads additional textures and render targets, draws, flips, and cleans up. This interval includes
CPU work and possible driver waits. It cannot isolate shader compilation or GPU execution.
[Separate validation runs and timestamp boundaries](draws.csv)

## The cache conflict and a lossless way to reduce it

Waterfront day alone uses 172.0 MiB of QOI or 186.3 MiB of RLZ4 on disk. Both expand to 1,825.1 MiB of
RGBA before mipmaps. Day and night share 26 of their 84 maps each. Counting the 142 distinct maps once
gives **3,889 MiB** under [Ren’Py’s cache formula](../../renpy/display/im.py#L80), leaving just 207 MiB
of the configured 4,096 MiB for other images. With ordinary UI and other entries, typical measured usage
at night reached 4,029 MiB.

The original benchmark skips the splash, but `game/splash.rpy` also registers a startup callback that
predicts the home background. Its 18 Bedroom maps add **687 MiB**. The modeled union is 4,576 MiB before
UI, close to the earlier trial’s 4,579 MiB peak. Clearing memory and disabling statement prediction
leave explicitly requested predictions active.

In three RLZ4 replays retaining home, all 18 Bedroom maps remained cached at night. Returning to day took
a median **1,090 ms** to reach all loaded flags. Removing the startup background request, as the in-game
inspector already does, brought this to **2.3 ms**. Some canceled work still finished. One filtered night
run retained three Bedroom maps. This explains pressure in the probe, without proving the cause of every
earlier 7–41.5 s stall. Story routes already replace predictions in several places, including
`game/chapter 1/location_schedule.rpy`. Measure those routes separately.

### Which maps can use RG8

A byte scan of all 1,317 shared QOIs found 439 used exclusively in the `normalTexture` slot by the
top-level GLBs. Mire uses this slot for packed lighting. The shader reads sky from red, sun from green,
and window portals from blue (`game/plugins/gltf_scene_bg.rpy`). **397 maps had zero blue and fully
opaque alpha everywhere. Keep the remaining 42 in RGBA.** Only apply this test to confirmed linear
data textures with compatible usage. [OpenGL’s RG sampling rules](https://registry.khronos.org/OpenGL/extensions/ARB/ARB_texture_rg.txt)
supply the missing components as zero and one.

| Standalone GPU test | Maps | Base and mip levels compared | Differing levels | Logical storage saved | RGBA8 → RG8 upload and mip time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Waterfront day and night | 48 | 534 | 0 | 246.7 MiB | 73.9 → 45.7 ms |
| All eligible maps | 397 | 4,490 | 0 | 2,427.9 MiB | 737.2 → 438.1 ms |

In a surfaceless EGL context, each map was uploaded both ways into immutable textures. A readback as RGBA
matched the input at level zero and matched between formats at every generated mip down to 1×1. Times sum
per-map medians of three warm, alternating-order passes including `glTexSubImage2D`, `glGenerateMipmap`
and `glFinish`. Storage allocation, packing and readback were excluded. These are prepacked transfers.
The totals describe logical texel bytes and isolated work on this driver. Physical driver allocation,
whole-scene parity and savings on other GPUs still need measurement. [Per-map evidence](lighting.csv)

For those 48 maps, an additional offline test packed RG before LZ4-HC compression. Payloads fell from
60.37 to 46.97 MiB. Summed warm raw decode times fell from 82.6 to 45.4 ms. This would require a distinct,
validated two-channel data path. The current RLZ4 header’s `3` flag means opaque **four-byte** pixels.
[Per-map block measurements](lighting-blocks.csv)

The [bake inventory](bakes.csv) uses `4 × floor(width × height × 1.34)` per unique external QOI with
surface caching off. The projected column halves this charge for eligible maps. Across 32 bakes,
73 of 496 possible two-bake combinations exceed 4 GiB before UI. RG8 would reduce that to 31. The
largest, Ferry Terminal night plus Waterfront day, still projects to 4,569 MiB. These are theoretical
pairs, independent of route frequency. Embedded maps, extra sampler variants, UI, staging buffers and
other GPU allocations can raise actual demand. The entire corpus is never assumed resident.

## 2D and decoder measurements

The fork’s [RLZ4 reader](../../src/pygame/rlz4_decode.c) checks the header and output length, runs native
`LZ4_decompress_safe` into one RGBA allocation, and lets SDL own that memory.
[The Cython loader](../../renpy/pygame/image.pyx#L122) releases the GIL during decode. This is the fastest
overall tested path for these large assets. HC12 is the **offline encoder setting**. Both LZ4 encoders
use the same [block decoder](https://github.com/lz4/lz4/blob/dev/doc/lz4_Block_format.md).
Mire’s verifier compared all 330 files in the existing heavy overlay, covering 2,238 megapixels. Every
RGBA byte and opacity flag matched. Single-thread reads and decodes took 7.37 s for QOI and 3.20 s for
RLZ4 in that run, with uncontrolled filesystem caching.

### Engine CPU work from resident bytes

| Sample | Source | Mean CPU per image, source → HC12 | Total MiB, source → HC12 |
| --- | --- | ---: | ---: |
| 41 battle frames | Runtime QOI | 2.39 → 1.99 ms | 14.70 → 6.79 |
| Same 41 frames | PNG originals | 12.94 → 1.99 ms | 6.38 → 6.79 |
| 6 character layers | PNG | 35.91 → 5.23 ms | 2.24 → 2.86 |
| 4 full-screen 3840×2160 images | PNG | 141.00 → 20.54 ms | 16.60 → 21.79 |
| 3 full-screen Swarm frames | Lossless WebP | 175.01 → 19.21 ms | 22.94 → 44.38 |
| 6 Waterfront 4096² textures | QOI | 41.21 → 18.94 ms | 38.84 → 44.66 |

[Per-file sizes and medians](images.csv) come from one warmup and five timed passes with rotating order.
The table averages the per-image medians. Samples include every fifteenth runtime manifest entry, named
sprite and screen examples, Swarm frames 1/8/15, and six textures spaced by encoded size. These choices
span different content and sizes. They are not weighted by frequency of play.

`pgrender.load_image(copy=False)` ran on resident bytes. The 2D timing adds the border copy and alpha
bounds check. The 3D sample stops after decode. These figures exclude storage, prediction, upload and
display. Dimensions, raw RGBA including hidden colors, opacity and 2D bounds matched. When exporting
WebP, [`cwebp -lossless -exact`](https://developers.google.com/speed/webp/docs/cwebp) preserves hidden RGB.

On the four full-screen PNGs, RLZ4 decode alone averaged **7.19 ms**. Preparing borders and bounds brought
that to **20.54 ms**. Move both operations off the critical frame. If still expensive, measure a build-time
bounds manifest keyed by source digest, preserving clipping, origin, transparent edges and hit testing.
For Swarm, the extra 21.44 MiB buys about 467 ms of aggregate CPU work. In a simple serial read-plus-decode
model this breaks even at about 46 MiB/s. Measure packaged reads on a real card before doubling those files.

**Check the resolution of battle effects.** `game/battle/data/skill_fx_data.rpy` specifies `FX_SCALE = 0.5`
and 12 fps. The current 601 runtime frames already occupy about 2,073 MiB expanded before cache cropping
or mipmaps. If full resolution means the original source canvas, regenerate from the masters using
`build_skill_fx.py` and remeasure. At the same crop fraction this means roughly four times the pixels.
Keep the sequence’s authored timing. Start preparing the chosen sequence during selection or its wind-up,
and release it on cancellation or completion. `game/battle/skill_fx.rpy` currently starts prediction when
the effect begins.

### LZ4 versus Zstandard

[Raw block timings](blocks.csv) isolate the compression choice on the same 13 large screen, Swarm and
Waterfront samples. Native LZ4 1.10 and [Zstandard](https://github.com/meta/zstd/blob/dev/README.md)
1.5.7 decoded into reused buffers. Each first output was checked byte-for-byte, then the decoder order
rotated over five timed passes. Reusing memory excludes most allocation and page-fault cost.

| Offline compressor | Total MiB | Mean raw decode per image |
| --- | ---: | ---: |
| LZ4-HC 12 | 110.83 | 10.20 ms |
| LZ4 default | 159.92 | 10.80 ms |
| Zstd 1 | 116.55 | 27.58 ms |
| Zstd 3 | 99.14 | 31.81 ms |
| Zstd 9 | 87.13 | 35.83 ms |

Zstd 9 saved 21% versus HC12 and used about 3.5 times the decode time. Consider it for distribution if
install size matters. Avoid another decompression layer on a frame-critical read. Keep PNG and lossless
WebP where storage wins and preloading covers their cost.

A separate [JPEG XL trial](jpeg-xl.csv) on the same 13 samples produced 61.02 MiB. The installed
[libjxl](https://github.com/libjxl/libjxl) 0.11.2 decoder averaged 2,227 ms per image on one thread.
The test used lossless effort 3, preserved invisible colors and checked decoded RGBA bytes against the source.
It included decoder setup, used a preallocated output buffer, and took the median of five warm runs per file.
This measures a full image codec on this build. The test ran separately from the block comparison and
briefly overlapped a game replay. It gives no reason to add a JPEG XL decoder to the critical path here.

## Original experiment priorities

1. **Predict a single destination while the player is occupied.** Use existing location ownership and
   [Ren’Py prediction](https://www.renpy.org/doc/html/displaying_images.html#renpy.start_predict) on a
   committed choice or deterministic dialogue beat. Stop requests the caller owns when the route changes.
   Keep the 0.5 s bounded preparation fallback and skip/rollback behavior. Track cache objects, loaded
   flags, the first complete draw and presentation separately. An unbounded wait can hang on eviction.
2. **Budget the overlap and investigate the first graphics call.** Count shared maps once and reserve
   measured room for UI, in-flight decodes, render targets and crowds. Deck already freezes the old
   image during departure. Verify that old live scene references are released once its snapshot is safe.
   When two sets cannot coexist, stage just the shared and immediately needed work first. Avoid raising
   the 4 GiB limit on unified memory without measuring peak usage and swap.
   Use [RenderDoc](https://github.com/baldurk/renderdoc) to identify first-use resources and
   [asynchronous GPU timers](https://registry.khronos.org/OpenGL/extensions/ARB/ARB_timer_query.txt)
   around uploads, mip generation, offscreen passes and draws. Compare a prewarmed first view against
   a cold one. Only move work under cover if it also fits the outgoing frame budget.
3. **Pilot RLZ4 on expensive 2D assets.** Retain logical filenames and fallback art. Mire’s
   `game/plugins/qoi_images.rpy` only aliases battle frames. [`pgrender`](../../renpy/display/pgrender.py#L178)
   probes renamed QOI by signature. RLZ4 needs the correct decoder hint or equally safe detection.
   Check `game/options.rpy` archive rules and test the packaged SDK. For 3D use Mire’s
   `prepare_rlz4_textures.py`, `verify_rlz4_textures.py` and `check_gltf_digest_parity.py`. Recheck
   bake pins and rebuild the SDK. In `gltf_scene_bg.rpy`, the relighting path only accepts QOI/PNG and
   `_texture_paths` only reuses QOI. The earlier study reproduced a two-pixel Apartment
   difference by renaming identical QOI files, so also compare deterministic final frames.
4. **Prototype RG8 on eligible maps.** Generate eligibility at bake time, keyed by content and material use.
   Start by testing RG8 storage with current RGBA inputs. Measure driver conversion separately from the
   prepacked path. Update cache and GL allocation accounting together and fall back on unsupported paths.
   Only then consider storing packed RG. The current three-worker decode cap, GL program cache and
   incremental texture frees already exist. Trace queue idle time before increasing concurrency. If upload
   copies dominate, compare a bounded, fenced [pixel buffer](https://wikis.khronos.org/opengl/Pixel_Buffer_Objects)
   ring against the existing worker and `glBufferData` path. Never wait on a busy buffer in the draw loop.

### Other tools worth considering

[Microsoft DirectStorage with GDeflate](https://devblogs.microsoft.com/directx/directstorage-1-1-now-available/)
can decompress directly into D3D12 resources on compatible Windows hardware. The tested Deck path uses
Linux OpenGL and SDL surfaces. A separate graphics integration would be required for that route.
[Meshopt’s glTF extension](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_meshopt_compression/README.md)
targets buffer views such as geometry. It cannot reduce the external texture working set measured here.
Only investigate geometry compression if import traces justify it, preserving verified vertex data and bake digests.

### Release evidence still needed

Run the packaged build on Deck Gaming Mode from both NVMe and microSD, plus a weaker integrated GPU.
Exercise cold and warm Waterfront, Ferry Terminal, Plaza Pier, Apartment, travel between heavy sets,
weather changes, rapid hover/cancel, skipping, rollback, save/load, battle onset and UI overlays.
Repeat transitions at least 30 times per configuration and stress sustained movement with normal sway
and crowds. Compare preloading enabled and disabled under the same clocks and power settings.

Use [MangoHud](https://github.com/flightlessmango/MangoHud) on Linux or
[PresentMon](https://github.com/GameTechDev/PresentMon) on Windows alongside engine markers. Log input
to first complete presented frame, p95/p99/worst intervals, missed refreshes, cache evictions, process
and GPU memory, swap and read throughput. For a zero-drop claim, count every missed refresh during active
motion at the target rate (16.67 ms at 60 Hz, 11.11 ms at 90 Hz), including the preload interval. Check
for visible placeholders, late texture reveals and pixel differences at identical camera and animation times.
A fast average alone cannot satisfy that target.

## Replaying the Waterfront test

Run from the fork root on Linux with built extensions, a populated Mire game cache in `../tmoma` and
either installed runtime copies or a verified overlay for RLZ4. Each output directory must be new. The [replay script](replay.py) uses
Mire’s existing probe, a temporary game mirror, separate saves and offscreen GL. It writes local JSON, logs
and screenshots. The commands below use the same paths as this Deck.

```sh
.venv/bin/python -B research/mire-loading/replay.py /tmp/mire-qoi
.venv/bin/python -B research/mire-loading/replay.py /tmp/mire-runtime --runtime --lead 2 --uhd
.venv/bin/python -B research/mire-loading/replay.py /tmp/mire-rlz4 --overlay ../tmoma/tmp/gltf_rlz4/heavy
.venv/bin/python -B research/mire-loading/replay.py /tmp/mire-early --overlay ../tmoma/tmp/gltf_rlz4/heavy --lead 2 --uhd
```

Use `--keep-home` for the original startup prediction or `--lead 0.8` for the shorter overlap.
`total_s` ends at the game cache check, `upload_s` ends at the loaded-flag check and `first_draw_s` records
the first Ren’Py frame timestamp after show. The replay asserts the renderer, drawable size, texture
completion and a recorded frame. The study used a five-second polling deadline. The shared replay allows
60 seconds so that hardware with stalls as long as the earlier 41.5 s case can report their duration.
Keep timeout failures in the results.

The study used the Deck’s AMD Custom GPU 0932, Mesa 26.2.5 radeonsi, NVMe, Linux GL2, dummy audio,
three preload workers, a 4K virtual canvas and disabled sway. Each cold trial ran in a fresh process
after advisory `POSIX_FADV_DONTNEED` for the two GLBs and their referenced textures. Other files and
driver caches could stay warm. Normal statement prediction was disabled. The two readiness checks poll
at 100 ms when waiting, so long waits are approximate. They can also change scheduling relative to the
earlier 10 ms probe. The table’s loading gaps exclude the head start and include a 50 ms tail.

The main series used 0.5 s stationary samples for the ordinary four-scene runs and 2 s for the day-only
prediction and 4K runs. The replay tool uses Mire’s three-second samples and four scenes. Its separate
validation results are in `draws.csv`. The two `draw-` runs additionally timed the render tree call and
stopped after the second camera. Blank cells mark unrecorded measurements. No timing here measures
physical scanout or the entire live transition.
