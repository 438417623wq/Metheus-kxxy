package dev.kroma.open

import java.io.File

internal data class QteEncodeStats(
    val waitMicros: Long,
    val totalMicros: Long,
    val residentLayers: Int,
    val bytesRead: Long,
    val weightCacheHits: Int,
    val prefixHit: Boolean,
    val prefixUsedTokens: Int,
    val prefixSavedTokens: Int
)
internal data class QteEncoding(val hidden: FloatArray, val stats: QteEncodeStats)
internal data class QteBatchEncoding(val hidden: List<FloatArray>, val stats: QteEncodeStats)

/**
 * Standalone native QTE (Qwen3.5-9B) accelerator (libmossqte.so).
 * Keeps a reusable DSP session, persistent worker threads, preloaded .f32 norms,
 * NEON-vectorized host ops, bounded host-RAM layer caching, causal prefix caching,
 * multi-prompt batch encoding, and persistent-session text refiner without touching
 * the 42-block DiT backbone's DSP budget.
 * Always falls back cleanly to stock Engine paths on any error.
 */
internal object MossQte {
    @Volatile private var loaded = false
    private var unavailable = false
    @Volatile private var stopping = false
    @Volatile private var prewarmStopping = false
    private var handle = 0L
    @Volatile private var ecoPower = false
    private var sessionKey = ""
    private var lastIds: IntArray? = null

    fun abort(on: Boolean) {
        stopping = on
        if (loaded) runCatching { cancel(on, false) }
    }

    fun abortPrewarm(on: Boolean) {
        prewarmStopping = on
        if (loaded) runCatching { cancel(on, true) }
    }

    @Synchronized fun closeSession() {
        if (handle != 0L) {
            runCatching { release(handle) }
            handle = 0L
            sessionKey = ""
            lastIds = null
        }
    }

    @Synchronized fun setEcoPower(on: Boolean) {
        ecoPower = on
        if (handle != 0L) runCatching { powerCornerNative(handle, if (on) 1 else 0) }
    }

    @Synchronized fun powerIdle() {
        if (handle != 0L) runCatching { powerIdleNative(handle) }
    }

    @Synchronized fun trimResident() {
        if (handle != 0L) runCatching { trim(handle) }
    }

    @Synchronized fun reclaimForDrawing(shortfallMb: Long) {
        if (handle == 0L || shortfallMb <= 0) return
        try {
            reclaimNative(handle, shortfallMb shl 20)
        } catch (_: UnsatisfiedLinkError) {
            trimResident()
        }
    }

    @Synchronized fun releaseIdleBuffers(shortfallMb: Long): Boolean {
        if (handle == 0L || shortfallMb <= 0) return false
        return try {
            releaseBuffersNative(handle, shortfallMb shl 20)
        } catch (_: UnsatisfiedLinkError) { false }
    }

    /** Release QTE's static DSP VA mappings (~286 MiB) before DiT while keeping host RAM cache intact. */
    @Synchronized fun unmapDspBuffers() {
        if (handle != 0L) runCatching { unmapDspNative(handle) }
    }

    /** Non-blocking OS page-cache readahead for non-resident QTE layers during DiT. */
    @Synchronized fun adviseWeights(maxLayers: Int = 32) {
        if (handle != 0L && !stopping) {
            runCatching { adviseNative(handle, maxLayers) }
        }
    }

    @Synchronized private fun ensureLoaded(): Boolean {
        if (unavailable) return false
        if (loaded) return true
        return try {
            System.loadLibrary("mossqte")
            cancel(stopping, false)
            cancel(prewarmStopping, true)
            loaded = true
            true
        } catch (_: LinkageError) {
            unavailable = true
            false
        }
    }

    /** Resolve QTE directory: use standalone moss_bundle/qte_q4 copy only when enabled and complete. */
    fun resolveDir(bundle: File, preferQ4: Boolean): File {
        val stock = File(bundle, "qte")
        if (!preferQ4) return stock
        val q4 = File(bundle, "qte_q4")
        return try {
            // The runtime reads format.txt. qte.json in legacy copies describes
            // the source Q8 model. A partially copied middle layer is not usable.
            val fmt = File(q4, "format.txt")
            if (!fmt.isFile || fmt.length() !in 2L..16L || fmt.readText().trim() != "q4") return stock
            if (completeQ4 { name -> File(q4, name).let { if (it.isFile) it.length() else 0L } }) q4 else stock
        } catch (_: java.io.IOException) { stock } catch (_: SecurityException) { stock }
    }

    internal fun completeQ4(bytes: (String) -> Long): Boolean {
        if (bytes("qte_emb.bf16") != 248320L * 4096 * 2 || bytes("qte_norm.f32") != 4096L * 4) return false
        return (0 until 32).all { i ->
            val linear = (i + 1) % 4 != 0
            val weights = 4096L * ((if (linear) 12352 else 10240) + 4096 + 3 * 12288) * 9 / 16
            bytes("qte_l$i.w") == weights && bytes("qte_l$i.f32") == (if (linear) 164608L else 34816L)
        }
    }

    internal fun w5LayerBytes(index: Int): Long {
        val input = if (index % 4 != 3) 12352L else 10240L
        fun bytes(n: Long) = n / 2 + n / 8 + n / 32
        return bytes(4096L * input) + bytes(4096L * 4096L) + 3L * bytes(4096L * 12288L)
    }

    internal fun completeW5A8(bytes: (String) -> Long): Boolean {
        if (bytes("qte_emb.bf16") != 248320L * 4096 * 2 || bytes("qte_norm.f32") != 4096L * 4) return false
        return (0 until 32).all { i ->
            bytes("qte_l$i.w") == w5LayerBytes(i) &&
                bytes("qte_l$i.f32") == (if (i % 4 != 3) 164608L else 34816L)
        }
    }

    /** Bake to the optional 4x-HMX format once, only when storage can hold all layer weights. */
    @Synchronized fun prepareW5A8(source: File, bundle: File, log: (String) -> Unit = {}): File? {
        if (Chip.detect()?.arch != "v81") return null
        val dst = File(bundle, "qte_w5a8")
        fun complete(dir: File) = completeW5A8 { name -> File(dir, name).let { if (it.isFile) it.length() else 0L } }
        try {
            val marker = File(dst, "format.txt")
            if (marker.isFile && marker.readText().trim() == "w5a8v2" && complete(dst)) return dst
            val weightBytes = (0 until 32).sumOf(::w5LayerBytes)
            val existing = (0 until 32).sumOf { File(dst, "qte_l$it.w").let { f -> if (f.isFile) f.length() else 0L } }
            val free = bundle.usableSpace
            if (free + existing < weightBytes + 512L * 1024 * 1024) {
                log("moss qte: W5A8 needs about ${((weightBytes + 512L * 1024 * 1024) shr 20)} MiB available; using ${source.name}")
                return null
            }
            if (!ensureLoaded()) return null
            val err = bakeW5A8Native(source.absolutePath, dst.absolutePath)
            if (err != 0 || !File(dst, "format.txt").isFile || !complete(dst)) {
                log("moss qte: W5A8 bake failed ($err); using ${source.name}")
                return null
            }
            log("moss qte: W5A8 weights ready (${weightBytes shr 20} MiB)")
            return dst
        } catch (_: java.io.IOException) {
            return null
        } catch (_: SecurityException) {
            return null
        }
    }

    internal fun commonPrefixLen(a: IntArray?, b: IntArray): Int {
        if (a == null) return 0
        val n = minOf(a.size, b.size)
        var i = 0
        while (i < n && a[i] == b[i]) i++
        return i
    }

    private fun acquireHandle(qteDir: File, log: (String) -> Unit): Pair<Long, Pair<Long, Long>>? {
        val arch = Chip.detect()?.arch ?: return null
        if (!ensureLoaded()) return null
        val dirRev = revision(qteDir)
        val availMb = MossCore.availableMb()
        var openMs = 0L
        val h = synchronized(this) {
            if (stopping || prewarmStopping) return null
            if (handle != 0L && sessionKey != dirRev) {
                runCatching { release(handle) }
                handle = 0L
                sessionKey = ""
                lastIds = null
            }
            if (handle == 0L) {
                val t0 = android.os.SystemClock.elapsedRealtime()
                val info = IntArray(4)
                val maxRes = if (qteDir.name == "qte_q4" || qteDir.name == "qte_w5a8") 32 else 12
                val created = create(arch, qteDir.absolutePath, maxRes, availMb, info)
                openMs = android.os.SystemClock.elapsedRealtime() - t0
                if (created == 0L) {
                    log("moss qte: native open failed, stock fallback")
                    return null
                }
                handle = created
                sessionKey = dirRev
                runCatching { powerCornerNative(created, if (ecoPower || MossCore.ecoPowerEnabled()) 1 else 0) }
                log("moss qte: opened fmt=${info[0]} resident_cap=${info[1]} wb_map=${info[2]} v81=${info[3]} avail=${availMb}MB (${openMs}ms)")
            } else if (availMb in 1..2000) {
                runCatching { trim(handle) }
            }
            handle
        }
        return h to (availMb to openMs)
    }

    @Synchronized fun encodeDetailed(qteDir: File, ids: IntArray, log: (String) -> Unit, prefixHint: Int = 0, allowPrefixCache: Boolean = true): QteEncoding? {
        if (ids.isEmpty() || !File(qteDir, "qte_l0.w").isFile) return null
        val (h, meta) = acquireHandle(qteDir, log) ?: return null
        val (availMb, openMs) = meta

        val effectiveHint = if (!allowPrefixCache) {
            -1
        } else synchronized(this) {
            val auto = commonPrefixLen(lastIds, ids)
            lastIds = ids.copyOf()
            when {
                prefixHint >= 8 && prefixHint < ids.size -> prefixHint
                auto >= 16 && auto < ids.size -> auto
                else -> 0
            }
        }

        val out = FloatArray(ids.size * 4096)
        val stats = LongArray(13)
        setEcoPower(MossCore.ecoPowerEnabled())
        val err = encodeNative(h, ids, effectiveHint, out, stats, availMb)
        MossPerf.record(MossPerf.Event.ENCODE, formatCode(qteDir).toLong(), err.toLong(), openMs, *stats)
        if (err == -99) throw InterruptedException("qte aborted")
        if (err != 0) {
            log("moss qte: encode failed ($err), closing session and falling back to stock")
            closeSession()
            return null
        }
        log(
            "moss qte: open=${openMs}ms emb=${stats[0] / 1000}ms wait=${stats[1] / 1000}ms " +
                "rpc=${stats[2] / 1000}ms gdn=${stats[3] / 1000}ms attn=${stats[4] / 1000}ms " +
                "cpu=${stats[5] / 1000}ms total=${stats[6] / 1000}ms " +
                "res=${stats[7]} hits=${stats[9]} read_mb=${stats[8] shr 20} " +
                "prefix_hit=${stats[10] != 0L} prefix_tokens=${stats[11]} prefix_saved=${stats[12]}"
        )
        return QteEncoding(out, stats.toQteStats())
    }

    fun encode(qteDir: File, ids: IntArray, log: (String) -> Unit, prefixHint: Int = 0, allowPrefixCache: Boolean = true): FloatArray? =
        encodeDetailed(qteDir, ids, log, prefixHint, allowPrefixCache)?.hidden

    /** Encode multiple prompts in one QTE weight pass (amortizes 3.89 GB weight stream). */
    @Synchronized fun encodeBatchDetailed(qteDir: File, idList: List<IntArray>, log: (String) -> Unit): QteBatchEncoding? {
        if (idList.size < 2 || idList.size > 8 || idList.any { it.isEmpty() }) return null
        if (!File(qteDir, "qte_l0.w").isFile) return null
        val (h, meta) = acquireHandle(qteDir, log) ?: return null
        val (availMb, openMs) = meta

        val total = idList.sumOf { it.size }
        val flat = IntArray(total)
        val lens = IntArray(idList.size)
        var pos = 0
        for (i in idList.indices) {
            val a = idList[i]
            System.arraycopy(a, 0, flat, pos, a.size)
            lens[i] = a.size
            pos += a.size
        }
        val out = FloatArray(total * 4096)
        val stats = LongArray(13)
        setEcoPower(MossCore.ecoPowerEnabled())
        val err = encodeBatchNative(h, flat, lens, out, stats, availMb)
        if (err == -99) throw InterruptedException("qte batch aborted")
        if (err != 0) {
            log("moss qte: batch encode failed ($err), closing session")
            closeSession()
            return null
        }
        log(
            "moss qte batch(${idList.size}): total=${stats[6] / 1000}ms wait=${stats[1] / 1000}ms " +
                "rpc=${stats[2] / 1000}ms gdn=${stats[3] / 1000}ms attn=${stats[4] / 1000}ms " +
                "hits=${stats[9]} read_mb=${stats[8] shr 20}"
        )
        val result = ArrayList<FloatArray>(idList.size)
        var off = 0
        for (len in lens) {
            result.add(out.copyOfRange(off * 4096, (off + len) * 4096))
            off += len
        }
        MossPerf.record(MossPerf.Event.ENCODE, formatCode(qteDir).toLong(), 0L, openMs, *stats)
        return QteBatchEncoding(result, stats.toQteStats())
    }

    fun encodeBatch(qteDir: File, idList: List<IntArray>, log: (String) -> Unit): List<FloatArray>? =
        encodeBatchDetailed(qteDir, idList, log)?.hidden

    private fun formatCode(qteDir: File) = when (qteDir.name) {
        "qte_q4" -> 4
        "qte_w5a8" -> 5
        else -> 8
    }

    private fun LongArray.toQteStats() = QteEncodeStats(
        waitMicros = getOrElse(1) { 0L },
        totalMicros = getOrElse(6) { 0L },
        residentLayers = getOrElse(7) { 0L }.toInt(),
        bytesRead = getOrElse(8) { 0L },
        weightCacheHits = getOrElse(9) { 0L }.toInt(),
        prefixHit = getOrElse(10) { 0L } != 0L,
        prefixUsedTokens = getOrElse(11) { 0L }.toInt(),
        prefixSavedTokens = getOrElse(12) { 0L }.toInt()
    )

    /** Run MOSS text refiner on the persistent QTE DSP session (zero extra DSP open/alloc). */
    @Synchronized fun refine(
        auxFile: File,
        hidden: FloatArray,
        t: Int,
        woffs: LongArray,
        boffs: LongArray,
        noffs: LongArray,
        ph: FloatArray,
        out: FloatArray,
        allowCache: Boolean = true
    ): Boolean {
        val h = synchronized(this) { if (stopping || prewarmStopping) 0L else handle }
        if (h == 0L || !auxFile.isFile) return false
        setEcoPower(MossCore.ecoPowerEnabled())
        val err = refineNative(h, auxFile.absolutePath, hidden, t, woffs, boffs, noffs, ph, allowCache, out)
        return err == 0 && out.all { it.isFinite() }
    }

    private external fun create(arch: String, dir: String, maxResident: Int, availMb: Long, info: IntArray): Long
    private external fun bakeW5A8Native(source: String, destination: String): Int
    private external fun encodeNative(h: Long, ids: IntArray, prefixHint: Int, out: FloatArray, stats: LongArray, availMb: Long): Int
    private external fun encodeBatchNative(h: Long, ids: IntArray, lens: IntArray, out: FloatArray, stats: LongArray, availMb: Long): Int
    private external fun adviseNative(h: Long, maxLayers: Int)
    private external fun refineNative(
        h: Long, auxPath: String, hidden: FloatArray, t: Int,
        woffs: LongArray, boffs: LongArray, noffs: LongArray, ph: FloatArray, allowCache: Boolean, out: FloatArray
    ): Int
    private external fun trim(h: Long)
    private external fun reclaimNative(h: Long, bytes: Long)
    private external fun releaseBuffersNative(h: Long, shortfall: Long): Boolean
    private external fun unmapDspNative(h: Long)
    private external fun powerCornerNative(h: Long, corner: Int): Int
    private external fun powerIdleNative(h: Long): Int
    private external fun release(h: Long)
    private external fun cancel(on: Boolean, prewarmOnly: Boolean)
}
