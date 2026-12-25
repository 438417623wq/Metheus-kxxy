package dev.kroma.open

import android.content.Context
import android.content.SharedPreferences
import java.io.File
import java.nio.FloatBuffer

/** Experimental MOSS-only host. Never share a native pointer with the release engine. */
internal object MossCore {
    const val MIN_AVAILABLE_MB = 5200L
    const val MIN_AVAILABLE_MB_I8 = 6800L
    // 42 standalone Q4 blocks occupy 2551.5 MiB. Allow another 1800 MiB
    // for activations, decoding and Android at the 1280-row allocation.
    private const val MIN_Q4_512_MB = 4352L
    const val MAX_V81_ROWS = 1280
    const val MIN_V81_ROWS = 256
    const val MAX_FULL_RES_ROWS = 4608
    private const val V81_CACHE_PREFS = "moss_v81_cache"
    private const val V81_ABI_TAG = "v81-r11"
    private var cachePrefs: SharedPreferences? = null
    private var apkStamp: Long = 0L
    @Volatile private var ecoPower = false
    @Volatile private var liveSession: Session? = null
    @Volatile var allowV81Fast = true
    @Volatile var allowV81Vae = true
    @Volatile var allowV81Cache = true

    fun init(ctx: Context) {
        val app = ctx.applicationContext
        cachePrefs = runCatching { app.getSharedPreferences(V81_CACHE_PREFS, Context.MODE_PRIVATE) }.getOrNull()
        ecoPower = runCatching { app.getSharedPreferences("kroma", Context.MODE_PRIVATE)
            .getBoolean(Kxxy.MOSS_ECO_POWER, false) }.getOrDefault(false)
        apkStamp = runCatching {
            @Suppress("DEPRECATION")
            app.packageManager.getPackageInfo(app.packageName, 0).lastUpdateTime
        }.getOrDefault(0L)
    }

    fun clearCalibrationCache() {
        cachePrefs?.edit()?.clear()?.apply()
    }

    // Resident.open checks model and adapter revisions on checkout. A running
    // session always owns that same snapshot, even if .set.txt is rewritten.
    internal class Calibration(dir: File, set: File?) {
        private val prefix = buildString {
            append(V81_ABI_TAG).append('|').append(BuildConfig.VERSION_CODE).append('|').append(apkStamp)
            append('|').append(revision(dir)).append('|')
            if (set == null) append("nolora") else {
                append(LoraSet.tag(set)).append('|').append(allowV81Fast)
                for (adapter in LoraSet.dirs(set)) append('|').append(revision(adapter))
            }
            append('|')
        }
        private val keys = HashMap<Int, String>()
        fun key(rows: Int) = keys.getOrPut(rows) {
            val raw = prefix + rows
            "m_" + raw.hashCode().toUInt().toString(16) + "_" + raw.length
        }
    }

    private fun readCachedMode(key: String?): Int {
        if (key == null || BuildConfig.MOSS_BENCH || !allowV81Cache) return 0
        val v = cachePrefs?.getInt(key, 0) ?: 0
        if (v == 7 && !allowV81Fast) return 0
        return if (v in 2..7) v else 0
    }

    private fun writeCachedMode(key: String?, mode: Int) {
        if (key == null || BuildConfig.MOSS_BENCH || !allowV81Cache) return
        val prefs = cachePrefs ?: return
        if (mode in 2..7) prefs.edit().putInt(key, mode).apply()
        else prefs.edit().remove(key).apply()
    }

    internal fun supportedRows(rows: Int) = rows in MIN_V81_ROWS..MAX_FULL_RES_ROWS && rows % 64 == 0
    internal fun reuseRows(rows: Int) = if (supportedRows(rows) && rows <= MAX_V81_ROWS) MAX_V81_ROWS else rows
    internal fun dspRoomFor(blockBytes: Long, rows: Int): Int {
        val blockMb = blockBytes shr 20
        if (blockMb <= 0L) return 0
        val scrMb = (rows.toLong() * (3072 * 6 + 8192 + 3072) * 2) shr 20
        return ((3300L - scrMb - 2 * blockMb) / blockMb).toInt().coerceAtLeast(0)
    }
    internal fun engineKind(resident: Boolean, diagnostic: Boolean, rows: Int, soc: String,
                            model: String, fusion: Boolean): String = when {
        !resident || diagnostic || !supportedRows(rows) || !soc.startsWith("SM8850", ignoreCase = true) -> "k2"
        fusion && model == "25102RKBEC" -> "moss-v81"
        rows != 1152 -> "k2"
        else -> "moss-core"
    }
    fun availableMb() = runCatching {
        File("/proc/meminfo").useLines { lines ->
            lines.first { it.startsWith("MemAvailable:") }.filter { it.isDigit() }.toLong() / 1024
        }
    }.getOrDefault(0L)
    private const val WEIGHT_BYTES = 63700992L // (4*3072² + 3*3072*8192) * 9/16
    private const val WEIGHT_BYTES_W5A8 = 74317824L // (4*3072² + 3*3072*8192) * 21/32
    private const val WEIGHT_BYTES_I8 = 120324096L // (4*3072² + 3*3072*8192) * 17/16
    internal fun minimumAvailableMb(blockBytes: Long, rows: Int, hasAdapter: Boolean, fusion: Boolean): Long = when {
        blockBytes == WEIGHT_BYTES_I8 -> MIN_AVAILABLE_MB_I8
        fusion && blockBytes == WEIGHT_BYTES && !hasAdapter && (rows == 1152 || rows == 1280) -> MIN_Q4_512_MB
        else -> MIN_AVAILABLE_MB
    }

    internal fun drawingAvailableMb(available: Long, minimum: Long): Long {
        if (available !in 1 until minimum) return available
        MossQte.reclaimForDrawing(minimum - available)
        val afterReclaim = availableMb()
        if (afterReclaim !in 1 until minimum) return afterReclaim
        MossQte.trimResident()
        val afterTrim = availableMb()
        if (minimum == MIN_Q4_512_MB && afterTrim in 1 until minimum &&
            MossQte.releaseIdleBuffers(minimum - afterTrim)) return availableMb()
        return afterTrim
    }
    private var loaded = false
    private var stopping = false
    @Synchronized fun abort(on: Boolean) {
        stopping = on
        if (loaded) cancel(on)
    }
    @Synchronized private fun load() {
        if (stopping) throw InterruptedException()
        if (!loaded) {
            System.loadLibrary("mosscore")
            cancel(false)
            loaded = true
        }
    }

    @Synchronized fun vdecDrop() {
        if (loaded) runCatching { vdecDropNative() }
    }

    fun setEcoPower(on: Boolean) {
        ecoPower = on
        liveSession?.setEcoPower(on)
        if (loaded) runCatching { vdecPowerNative(if (on) 1 else 0) }
    }

    internal fun ecoPowerEnabled() = ecoPower

    fun idleDsp() {
        liveSession?.idleDsp()
        if (loaded) runCatching { vdecIdleNative() }
    }

    /** Private v81 VAE decoder (persistent 7+1 crew + OPT_HMXG + reusable 512x512 scratch). */
    fun vdec(dir: File, z: FloatArray, H: Int, W: Int, decoderEligible: Boolean, times: IntArray = IntArray(32), qwen: Boolean = false): IntArray? {
        if (!allowV81Vae || !decoderEligible || Chip.detect()?.arch != "v81" || !File(dir, "vdec.w").isFile) return null
        return try {
            load()
            vdecPowerNative(if (ecoPower) 1 else 0)
            val px = IntArray(64 * H * W)
            val err = Resident.auxiliary({ vdecDrop() }) {
                vdecNative(dir.absolutePath, z, H, W, if (qwen) 1 else 0, px, times)
            }
            if (err == 0) px else null
        } catch (_: LinkageError) { null }
        catch (_: InterruptedException) { throw InterruptedException() }
        catch (_: RuntimeException) { null }
    }

    /** Fused private v81 VAE decoder: single-pass BN + 2x2 unpatchify + HMX layout directly in C. */
    fun vdecLatent(dir: File, x0: FloatArray, mean: FloatArray, std: FloatArray, gh: Int, gw: Int,
                   decoderEligible: Boolean, times: IntArray = IntArray(32)): IntArray? {
        if (!allowV81Vae || !decoderEligible || Chip.detect()?.arch != "v81" || !File(dir, "vdec.w").isFile) return null
        return try {
            load()
            vdecPowerNative(if (ecoPower) 1 else 0)
            val px = IntArray(256 * gh * gw)
            val err = Resident.auxiliary({ vdecDrop() }) {
                vdecLatentNative(dir.absolutePath, x0, mean, std, gh, gw, px, times)
            }
            if (err == 0) px else null
        } catch (_: LinkageError) { null }
        catch (_: InterruptedException) { throw InterruptedException() }
        catch (_: RuntimeException) { null }
    }

    // Supports MOSS Q4 (optional single plain adapter), baked no-LoRA W8A8 INT8 (i8), and v81 W5A8.
    private fun supportedLayout(dir: File, set: File?, rows: Int, keep: Int, fusion: Boolean): Boolean {
        if (!supportedRows(rows) || dir.absolutePath.length > 400) return false
        if (!File(dir, "moss.txt").isFile || File(dir, "klein.txt").exists() || File(dir, "kdebug").exists()) return false
        val fmtFile = File(dir, "format.txt")
        if (!fmtFile.isFile || fmtFile.length() !in 2..16) return false
        val fmt = fmtFile.readText().trim()
        val w4Marker = File(dir, "w4a8.txt")
        val isW5a8 = w4Marker.isFile && runCatching { w4Marker.readText().trim() }.getOrNull() == "w5a8"
        if (w4Marker.isFile && !isW5a8) return false
        val isI8 = fmt == "i8" && !isW5a8
        if (isW5a8) {
            if (!fusion || fmt != "q4" || set != null || keep < 40) return false
        } else if (isI8) {
            if (set != null || keep < 20) return false
        } else {
            if (fmt != "q4" || keep < 40) return false
        }
        val expectedWeight = when {
            isW5a8 -> WEIGHT_BYTES_W5A8
            isI8 -> WEIGHT_BYTES_I8
            else -> WEIGHT_BYTES
        }
        for (i in 0 until 42) {
            if (File(dir, "weights_b$i.f16").length() != expectedWeight ||
                File(dir, "params_b$i.f32").length() != (8L * 3072 + 256) * 4) return false
        }
        if (set == null) return true
        val adapter = LoraSet.dirs(set).singleOrNull() ?: return false
        return plainAdapter(adapter)
    }

    // A standalone W5 model has no Q4 fallback. A missing marker must never
    // turn its longer packed blocks into input for the Q4 decoder or baker.
    fun packedW5(dir: File) = File(dir, "w4a8.txt").exists() ||
        (File(dir, "moss.txt").isFile && File(dir, "weights_b0.f16").length() == WEIGHT_BYTES_W5A8)

    private class BakeTarget(val dir: File, val tag: String, val blockBytes: Long, val format: Int) {
        fun matches(): Boolean = runCatching {
            File(dir, "tag.txt").readText() == tag && File(dir, "format.txt").isFile &&
                (format != 4 || File(dir, "w4a8.txt").readText().trim() == "w5a8") &&
                File(dir, "weights_b0.f16").length() == blockBytes && File(dir, "weights_b41.f16").length() == blockBytes
        }.getOrDefault(false)
    }

    private fun bakeTarget(base: File, set: File?, targetFmt: Int): BakeTarget {
        val outName = when (targetFmt) {
            4 -> "engine_w4a8"
            3 -> "engine_i8"
            else -> "engine_lora"
        }
        val out = File(base.parentFile, outName)
        val w0 = File(base, "weights_b0.f16")
        val setTag = set?.let { runCatching { LoraSet.tag(it) }.getOrNull() } ?: "nolora"
        val tag = if (targetFmt == 4) "moss|w5a8v1|$setTag|${w0.length()}|${w0.lastModified()}"
                  else "moss|$targetFmt|$setTag|${w0.length()}|${w0.lastModified()}"
        val expectedWeight = when (targetFmt) {
            4 -> WEIGHT_BYTES_W5A8
            3 -> WEIGHT_BYTES_I8
            else -> WEIGHT_BYTES
        }
        return BakeTarget(out, tag, expectedWeight, targetFmt)
    }

    fun cachedBake(base: File, set: File?, targetFmt: Int): File? =
        bakeTarget(base, set, targetFmt).takeIf { it.matches() }?.dir

    /** Bake MOSS LoRAs into a cached standalone copy (targetFmt: 2=Q4 engine_lora, 3=i8 engine_i8, 4=W5A8 engine_w4a8). */
    fun bake(base: File, set: File?, targetFmt: Int, log: (String) -> Unit): File? {
        if (targetFmt !in 2..4 || packedW5(base)) return null
        if (!File(base, "moss.txt").isFile || !File(base, "weights_b0.f16").isFile) return null
        if (targetFmt == 2 && set == null) return base
        val target = bakeTarget(base, set, targetFmt)
        val out = target.dir
        val outName = out.name
        if (target.matches()) {
            log("moss bake: reused cached $outName")
            return out
        }
        return try {
            val need = target.blockBytes * 42L + Custom.SPARE
            val existing = out.takeIf { it.isDirectory }?.listFiles()?.sumOf { it.length() } ?: 0L
            val free = android.os.StatFs(base.absolutePath).availableBytes + existing
            if (free < need) {
                log("moss bake: need ${Custom.gbUp(need)}GB free for $outName (${free shr 30}GB free), using unbaked")
                return null
            }
            load()
            out.deleteRecursively()
            if (!out.mkdirs() && !out.isDirectory) return null
            val t0 = System.currentTimeMillis()
            val used = Engine.bakingWith({ bakeProgress() }, 42) {
                bakeMoss(base.absolutePath, set?.absolutePath.orEmpty(), out.absolutePath, targetFmt)
            }
            if (used < 0) {
                out.deleteRecursively()
                if (used == -99) throw InterruptedException("moss bake aborted")
                log("moss bake: failed ($used), using unbaked")
                return null
            }
            File(out, "tag.txt").writeText(target.tag)
            val label = when (targetFmt) { 4 -> "W5A8"; 3 -> "INT8 (i8)"; else -> "Q4" }
            log("moss bake: ready ($label, $used matrices, ${(System.currentTimeMillis() - t0) / 1000.0}s)")
            out
        } catch (e: InterruptedException) {
            out.deleteRecursively()
            throw e
        } catch (_: LinkageError) {
            log("moss bake: native library unavailable")
            null
        } catch (t: Throwable) {
            out.deleteRecursively()
            log("moss bake: skipped (${t.message})")
            null
        }
    }
    fun plainAdapter(adapter: File): Boolean {
        if (adapter.absolutePath.length > 150) return false
        val files = adapter.listFiles()?.filter { it.name.startsWith("layers.") } ?: return false
        val pairs = files.filter { it.name.endsWith(".A.f16") }
        if (pairs.isEmpty() || files.size != pairs.size * 2) return false
        val name = Regex("layers[.]([0-9]+)[.]proj[.](q|k|v|o|ffn_gate|ffn_up|ffn_down)")
        return pairs.all { a ->
            val base = a.name.removeSuffix(".A.f16")
            val match = name.matchEntire(base) ?: return false
            if (match.groupValues[1].toIntOrNull() !in 0..41) return false
            val op = match.groupValues[2]
            val k = if (op == "ffn_down") 8192 else 3072
            val n = if (op == "ffn_gate" || op == "ffn_up") 8192 else 3072
            val rank = a.length() / (2 * k)
            rank in 1..128 && a.length() == rank * 2 * k && File(adapter, "$base.B.f16").length() == rank * 2 * n
        }
    }

    // Keep the admission decision on the checked-out engine, including on a resident cache hit.
    class OpenResult(val session: Session? = null, val q4MemoryFallback: Boolean = false)

    fun open(dir: File, set: File?, rows: Int, liveAvail: Long, keep: Int, fusion: Boolean, log: (String) -> Unit): OpenResult {
        try {
            val minimum = minimumAvailableMb(File(dir, "weights_b0.f16").length(), rows, set != null, fusion)
            val valid = supportedLayout(dir, set, rows, keep, fusion)
            if (!valid || liveAvail < minimum) {
                MossPerf.record(MossPerf.Event.CORE, 0, 0, 0, 0, 0, -708, liveAvail, keep.toLong())
                val reason = when {
                    valid -> "memory"
                    keep < (if (minimum == MIN_AVAILABLE_MB_I8) 20 else 40) -> "slots"
                    else -> "layout or adapter"
                }
                log("moss core: stock ($reason: rows=$rows, keep=$keep, available=$liveAvail)")
                // The 512 decoder has its own buffers. A RAM fallback for the
                // 42 drawing layers can still use the same pixel conversion.
                return OpenResult(q4MemoryFallback = valid && minimum == MIN_Q4_512_MB && liveAvail in 1 until minimum)
            }
            load()
            // Reclaim QTE's ~286 MiB static DSP VA mapping before mapping 42 DiT layers (host RAM cache stays intact).
            MossQte.unmapDspBuffers()
            val info = IntArray(6)
            val w5 = File(dir, "w4a8.txt").isFile
            val calibration = if (fusion && !w5 && !BuildConfig.MOSS_BENCH && allowV81Cache) Calibration(dir, set) else null
            val cached = readCachedMode(calibration?.key(rows))
            val h = createV81R3("v81", dir.absolutePath, "", set?.absolutePath.orEmpty(),
                File(dir,"moss_aux.f16").absolutePath, rows, fusion, BuildConfig.MOSS_BENCH, allowV81Fast, cached, info)
            if (h == 0L) info[5] = -709
            MossPerf.record(MossPerf.Event.CORE, *info.map { it.toLong() }.toLongArray(), liveAvail, keep.toLong())
            if (h != 0L) {
                val engineLabel = when {
                    w5 -> "W5A8"
                    runCatching { File(dir, "format.txt").readText().trim() }.getOrNull() == "i8" -> "INT8"
                    else -> "Q4"
                }
                val session = Session(h, calibration, engineLabel, rows)
                try {
                    liveSession = session
                    session.setEcoPower(ecoPower)
                    log("moss core: resident=${info[0]} slots=${info[1]} mapped=${info[2]} map_status=${info[3]}")
                    if (fusion) log("moss v81: mode=${info[4]} status=${info[5]} cached=$cached")
                    return OpenResult(session)
                } catch (t: Throwable) { session.close(); throw t }
            }
            synchronized(this) { if (stopping) throw InterruptedException() }
        } catch (_: LinkageError) { log("moss core: library unavailable") }
        catch (_: SecurityException) { log("moss core: cannot access files") }
        catch (_: java.io.IOException) { log("moss core: metadata unavailable") }
        log("moss core: stock fallback")
        return OpenResult()
    }

    class Session(
        private var h: Long,
        private val calibration: Calibration? = null,
        val engineLabel: String = "Q4",
        private var activeRows: Int = 0
    ) : AutoCloseable {
        val stats = LongArray(36)
        @Synchronized fun setEcoPower(on: Boolean) {
            if (h != 0L) runCatching { powerCornerNative(h, if (on) 1 else 0) }
        }
        @Synchronized fun idleDsp() { if (h != 0L) runCatching { powerIdleNative(h) } }
        fun linear(off: Long, n: Int, k: Int, x: FloatArray, m: Int, out: FloatArray) =
            linear(h, off, n, k, x, m, out)
        fun packVideo(off: Long, seq: FloatBuffer, tokens: FloatArray, bias: FloatArray?, text: FloatArray, count: Int) =
            try { videoInput(h, off, seq, tokens, bias, text, count) } catch (_: UnsatisfiedLinkError) { false }
        fun projectHead(off: Long, seq: FloatBuffer, norm: FloatArray, mod: FloatArray, tokens: FloatArray) =
            try { videoHead(h, off, seq, norm, mod, tokens) } catch (_: UnsatisfiedLinkError) { false }
        fun run(seq: FloatBuffer, tv: FloatBuffer, cos: FloatBuffer, sin: FloatBuffer, valid: Int, rows: Int): Int {
            MossQte.unmapDspBuffers()
            val key = calibration?.key(rows)
            val cached = if (rows == activeRows) 0 else readCachedMode(key)
            val err = step(h, seq, tv, cos, sin, valid, rows, BuildConfig.MOSS_BENCH, cached, stats)
            activeRows = rows
            if (err == 0 && !BuildConfig.MOSS_BENCH) {
                val started = stats[7].toInt()
                val after = stats[8].toInt()
                val status = stats[9]
                val verified = stats[10]
                val replay = stats[12]
                if (replay != 0L || status != 0L) {
                    writeCachedMode(key, 0)
                } else if (started == 1 && after in 2..7 && verified == 42L) {
                    writeCachedMode(key, after)
                }
            } else if (err != 0 && err != -99) {
                writeCachedMode(key, 0)
            }
            return err
        }
        @Synchronized fun unmapBeforeVae(partial: Boolean = true, pixels: Int = 512 * 512) {
            if (h != 0L) unmap(h, partial, pixels)
        }
        @Synchronized fun progress() = if (h == 0L) 0 else progress(h)
        @Synchronized override fun close() {
            if (h != 0L) { release(h); h = 0L }
            if (liveSession === this) liveSession = null
        }
        fun timing(): String {
            val mapped = stats[4]
            val gap = stats[1] - stats[0]
            val sample = if (stats[6] == 0L && mapped in 1 until stats[3])
                ", mapped_us=" + stats[5] / mapped + ", other_us=" + (gap - stats[5]) / (stats[3] - mapped) else ""
            val detail = if (stats[7] == 0L && stats[9] == 0L) "" else
                ", batches=" + stats[6] + ", v81=" + stats[7] + "->" + stats[8] + ", status=" + stats[9] +
                ", verified=" + stats[10] + ", replay=" + stats[12] + ", vtcm_kb=" + stats[13]
            return ", reads=" + stats[2] + ", calls=" + stats[3] + ", rpc_ms=" + stats[1]/1000 + ", mapped=" + mapped + sample + detail
        }
    }

    private external fun createV81R3(arch: String, dir: String, empty: String, set: String, aux: String,
                                     rows: Int, fusion: Boolean, audit: Boolean, allowFast: Boolean, cachedMode: Int, info: IntArray): Long
    private external fun release(h: Long)
    private external fun powerCornerNative(h: Long, corner: Int): Int
    private external fun powerIdleNative(h: Long): Int
    private external fun cancel(on: Boolean)
    private external fun progress(h: Long): Int
    private external fun linear(h: Long, off: Long, n: Int, k: Int, x: FloatArray, m: Int, out: FloatArray): Int
    private external fun videoInput(h: Long, off: Long, seq: FloatBuffer, tokens: FloatArray, bias: FloatArray?,
                                    text: FloatArray, count: Int): Boolean
    private external fun videoHead(h: Long, off: Long, seq: FloatBuffer, norm: FloatArray, mod: FloatArray,
                                   tokens: FloatArray): Boolean
    private external fun unmap(h: Long, partial: Boolean, pixels: Int)
    private external fun step(h: Long, seq: FloatBuffer, tv: FloatBuffer, cos: FloatBuffer, sin: FloatBuffer,
                              valid: Int, rows: Int, audit: Boolean, cachedMode: Int, stats: LongArray): Int
    private external fun vdecNative(dir: String, z: FloatArray, h: Int, w: Int, qw: Int, px: IntArray, times: IntArray): Int
    private external fun vdecLatentNative(dir: String, x0: FloatArray, mean: FloatArray, std: FloatArray,
                                          gh: Int, gw: Int, px: IntArray, times: IntArray): Int
    private external fun vdecDropNative()
    private external fun vdecPowerNative(corner: Int): Int
    private external fun vdecIdleNative(): Int
    private external fun bakeMoss(base: String, set: String, out: String, targetFmt: Int): Int
    private external fun bakeProgress(): Int
}
