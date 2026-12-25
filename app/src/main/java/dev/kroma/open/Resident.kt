package dev.kroma.open

import android.app.ActivityManager
import android.content.Context
import android.content.SharedPreferences
import android.os.SystemClock
import java.io.File
import java.util.concurrent.ScheduledThreadPoolExecutor
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong

internal data class ResidentOptions(val enabled: Boolean, val cache: Boolean, val minutes: Int) {
    companion object {
        const val ON = "kxxy_resident"
        const val CACHE = "kxxy_resident_text"
        const val MINUTES = "kxxy_resident_minutes"
        val times = listOf(1, 5, 10, 30, 60, 0)
        fun read(p: SharedPreferences) = ResidentOptions(
            p.getBoolean(Kxxy.ENABLED, false) && p.getBoolean(ON, false),
            p.getBoolean(CACHE, true), p.getInt(MINUTES, 10).takeIf { it in times } ?: 10)
    }
    fun expired(idleMs: Long) = minutes > 0 && idleMs >= minutes * 60000L
}

// Only file metadata is read. The model and adapters can be replaced in place.
internal fun revision(dir: File): String = buildString {
    append(dir.absolutePath)
    dir.listFiles()?.filter { it.isFile && !it.name.startsWith('.') && it.name != "kdebug" }
        ?.sortedBy { it.name }?.forEach { append('|').append(it.name).append(':').append(it.length()).append(':').append(it.lastModified()) }
}

internal data class DrawingKey(val kind: String, val weights: String, val rows: Int, val blocks: Int,
                               val context: Int, val adapters: String?, val mode: String, val diagnostic: Boolean)

/** A checked out handle belongs exclusively to the drawing worker. Only parked handles may be evicted. */
internal class EngineSlot {
    private var key: DrawingKey? = null
    private var parked: AutoCloseable? = null
    private var borrowed: AutoCloseable? = null
    var reused = false
        private set
    val ready get() = parked != null
    fun dropRecoveredFallback(next: DrawingKey, available: () -> Long): Boolean {
        if (next != key) return false
        val retryAtMb = (parked as? Engine.K2)?.retryAtMb ?: return false
        return available() >= retryAtMb && drop()
    }
    fun unmapParked(): Boolean {
        val core = (parked as? Engine.K2)?.core ?: return false
        core.unmapBeforeVae(partial = false)
        return true
    }
    fun drop(): Boolean {
        val old = parked ?: return false
        parked = null
        old.close()
        return true
    }
    fun take(next: DrawingKey, open: () -> AutoCloseable?): AutoCloseable? {
        check(borrowed == null)
        val current = key
        if (next != current && parked != null) {
            val canResize = next.kind == "moss-v81" && (parked as? Engine.K2)?.core != null &&
                current != null && MossCore.reuseRows(current.rows) == MossCore.reuseRows(next.rows) &&
                current.copy(rows = next.rows) == next
            if (!canResize) drop()
        }
        key = next
        reused = ready
        val value = parked ?: open()
        parked = null
        borrowed = value
        return value
    }
    fun giveBack(value: AutoCloseable, keep: Boolean) {
        if (borrowed !== value) { value.close(); return }
        borrowed = null
        if (keep) parked = value else value.close()
    }
    fun clear() {
        drop()
        borrowed?.close()
        borrowed = null
        key = null
        reused = false
    }
}

internal data class PromptKey(val model: String, val source: String, val negative: String, val width: Int,
                              val height: Int, val adapters: List<Pair<String, Int>>, val files: List<String>, val translate: Boolean)
/** Details of the encoder pass that produced a cached MOSS text feature. */
internal data class TextEncodeInfo(
    val format: String,
    val backend: String,
    val source: String,
    val elapsedMs: Long,
    val batchSize: Int = 1,
    val prefixEnabled: Boolean = false,
    val qte: QteEncodeStats? = null
)
internal data class Features(val data: FloatArray, val tokens: Int, val extra: FloatArray? = null, val textInfo: TextEncodeInfo? = null) {
    val bytes get() = 4L * (data.size + (extra?.size ?: 0))
}
internal class PromptGroup {
    var translation: Pair<String, String>? = null
    var actual: Pair<String, String>? = null
    val fields = mutableMapOf<String, Features>()
    val bytes get() = fields.values.sumOf { it.bytes }
}
internal class PromptCache(private val limit: Long) {
    private val groups = LinkedHashMap<PromptKey, PromptGroup>(6, 0.75f, true)
    val size get() = groups.size
    val hasResults get() = groups.values.any { it.translation != null || it.fields.isNotEmpty() }
    fun clear() = groups.clear()
    fun group(key: PromptKey): PromptGroup {
        val g = groups.getOrPut(key) { PromptGroup() }
        trim()
        return g
    }
    fun trim() {
        while (size > 5 || groups.values.sumOf { it.bytes } > limit) groups.remove(groups.keys.first())
    }
}

/** Generation, manual release and expiry share one worker. No UI thread can close a live DSP session. */
internal object Resident {
    enum class State { EMPTY, WORKING, READY, TEXT, RELEASING }
    @Volatile var state = State.EMPTY
        private set
    @Volatile var model = ""
        private set
    @Volatile private var owner: Thread? = null
    private val worker = ScheduledThreadPoolExecutor(1) { r -> Thread(r, "image-worker").also { owner = it } }.apply { removeOnCancelPolicy = true }
    private var timer: ScheduledFuture<*>? = null
    private val epoch = AtomicLong()
    private var generation = 0L
    private var idleSince = 0L
    private val slot = EngineSlot()
    private var tokenizer: Pair<String, QwenTok>? = null
    fun tokenizer(dir: File): QwenTok {
        if (!enabled || !options.cache) return QwenTok(dir)
        val files = revision(dir)
        return tokenizer?.takeIf { it.first == files }?.second ?: QwenTok(dir).also { tokenizer = files to it }
    }
    private val cache = PromptCache(minOf(64L shl 20, Runtime.getRuntime().maxMemory() / 8))
    private val mossModCache = LinkedHashMap<String, Pair<FloatArray, FloatArray>>(32, 0.75f, true)
    private val mossTextCache = LinkedHashMap<String, Features>(16, 0.75f, true)
    private val mossTransCache = LinkedHashMap<String, Pair<String, String>>(16, 0.75f, true)
    private var mossEngineRev = ""
    private var mossTransRev = ""
    private var mossAuxSlot: Pair<String, Engine.MossAux>? = null
    private var allowEvict = true
    private var group: PromptGroup? = null
    private var options = ResidentOptions(false, false, 10)
    private var app: Context? = null
    private var status: ((Int) -> Unit)? = null
    private var stopped: (() -> Boolean)? = null
    private var fallback = false
    private var reserveMb = 0
    // The VAE needs scratch and output in the same 32-bit DSP space. Keep at least
    // the two streaming buffers. Large decodes can still evict the parked engine.
    fun drawingBudgetMb() = if (enabled) 3300 - reserveMb else 3300
    val enabled get() = options.enabled && !fallback && generation == epoch.get()
    val managesText get() = options.enabled
    val canCacheMossText get() = enabled && options.cache && Thread.currentThread() === owner
    // Only the owner checks this, before starting any background file reads.
    fun canPrefetch() = Thread.currentThread() === owner && !slot.ready && !fallback &&
        generation == epoch.get() && !memoryLow()
    fun submit(task: () -> Unit) { worker.execute(task) }
    private fun memoryLow(): Boolean {
        val ctx = app ?: return false
        return try {
            val info = ActivityManager.MemoryInfo()
            ctx.getSystemService(ActivityManager::class.java).getMemoryInfo(info)
            val vm = Runtime.getRuntime()
            val freeHeap = vm.maxMemory() - (vm.totalMemory() - vm.freeMemory())
            info.lowMemory || info.availMem < maxOf(info.threshold * 2, 1024L shl 20) || freeHeap < (48L shl 20)
        } catch (_: RuntimeException) { true }
    }
    private fun dropMossAux() {
        mossAuxSlot?.second?.close()
        mossAuxSlot = null
    }
    private fun clearSubCaches() {
        mossModCache.clear()
        mossTextCache.clear()
        synchronized(mossTransCache) { mossTransCache.clear() }
    }
    private fun trimMossTextCache() {
        val limit = minOf(32L shl 20, Runtime.getRuntime().maxMemory() / 12)
        while (mossTextCache.size > 12 || mossTextCache.values.sumOf { it.bytes } > limit) {
            mossTextCache.remove(mossTextCache.keys.first())
        }
    }
    private val hasAnyTextCache get() = cache.hasResults || mossTextCache.isNotEmpty() || synchronized(mossTransCache) { mossTransCache.isNotEmpty() } || mossModCache.isNotEmpty()
    private fun clear() {
        timer?.cancel(false); timer = null
        slot.clear(); cache.clear(); clearSubCaches(); dropMossAux(); MossQte.closeSession(); Engine.vdecDrop()
        group = null; tokenizer = null; mossEngineRev = ""; mossTransRev = ""
        if (model == "moss") MossText.clear()
        model = ""; state = State.EMPTY
    }
    fun release() {
        epoch.incrementAndGet()
        MossPrewarm.cancel()
        if (state != State.EMPTY) state = State.RELEASING
        submit { clear() }
    }
    fun releaseQte() = submit { MossQte.closeSession() }
    fun clearText() = submit {
        cache.clear(); clearSubCaches(); group = null; tokenizer = null; MossText.clear()
        if (state == State.TEXT) clear()
    }
    // Let the driver reclaim the previous MOSS buffers while the user is still
    // in settings. Never interrupt drawing, discard prompt features or touch other models.
    fun mossModeChanged() = submit {
        if (model == "moss" && state == State.READY && slot.drop()) {
            state = if (hasAnyTextCache) State.TEXT else State.EMPTY
            if (state == State.EMPTY) clear()
            Logs.add("moss core: released parked engine after switch")
        }
    }
    fun reschedule(minutes: Int) = submit {
        options = options.copy(minutes = minutes)
        if (state == State.READY || state == State.TEXT) checkIdle()
    }
    private var dspIdled = false
    private fun checkIdle() {
        timer?.cancel(false)
        val elapsed = SystemClock.elapsedRealtime() - idleSince
        if (options.expired(elapsed) || memoryLow() || generation != epoch.get()) { clear(); return }
        if (elapsed >= 15000L && !dspIdled) {
            MossCore.idleDsp()
            MossQte.powerIdle()
            dspIdled = true
        }
        val delay = if (options.minutes == 0) 15000L else minOf(15000L, options.minutes * 60000L - elapsed)
        timer = worker.schedule({ checkIdle() }, delay, TimeUnit.MILLISECONDS)
    }
    private var oneShot = false
    private var warming = false
    fun begin(host: MainActivity, preheat: Boolean = false) {
        ChatRuntime.beforeDrawing(host)
        warming = preheat
        dspIdled = false
        timer?.cancel(false); timer = null
        generation = epoch.get(); fallback = false
        app = host.applicationContext
        options = ResidentOptions.read(host.prefs)
        // Preheating with retention off keeps the handle only for the next job.
        oneShot = !options.enabled && (preheat || oneShot && slot.ready)
        if (oneShot) options = options.copy(enabled = true, cache = false, minutes = 10)
        val pressure = options.enabled && memoryLow()
        if (pressure || !options.enabled || options.expired(SystemClock.elapsedRealtime() - idleSince)) clear()
        if (options.enabled) MossText.clear()
        if (pressure) fallback = true
        if (!options.cache) { tokenizer = null; cache.clear(); clearSubCaches() }
        status = { if (!host.stopRequested) host.status(tr(it)) }
        stopped = { host.stopRequested }
    }
    fun prepare(root: File, job: MainActivity.Job, negative: String, translate: Boolean) {
        group = null
        if (model != job.model && model.isNotEmpty()) {
            clear(); Engine.vdecDrop()
        }
        if (enabled && memoryLow()) { clear(); fallback = true }
        if (!enabled || job.model == "yue") return
        model = job.model; state = State.WORKING
        val tile = if (model == "zimage") 1280 else 1408
        val bytes = if (model == "zimage") 1536L else 1088L
        reserveMb = 384 + ((minOf(job.w, tile) * minOf(job.h, tile) * bytes) shr 20).toInt()
        if (!options.cache) return
        val b = File(root, model + "_bundle")
        val dir = Custom.engineDir(root, model) ?: File(b, "engine")
        if (model == "moss") {
            mossEngineRev = revision(dir)
            mossTransRev = if (translate) revision(File(root, "plamo")) else ""
        }
        val files = buildList {
            add(revision(dir)); add(revision(File(b, "tok"))); add(revision(File(root, "tok")))
            add(Advanced.loraMode)
            when (model) {
                "moss" -> add(revision(File(b, "qte")))
                "sdxl" -> { add(revision(File(b, "te"))); add(revision(File(dir, "te"))) }
                "krea", "anima" -> {
                    add(revision(File(root, model))); add(revision(File(root, model + "/kte")))
                    add(revision(File(root, model + "/te"))); add(revision(File(root, model + "/tok")))
                }
                else -> add(revision(File(b, "kte")))
            }
            for ((name, _) in job.loras) add(revision(File(root, "lora/$model/$name")))
            if (translate) { add(revision(File(root, "plamo"))); add(revision(File(root, "tags"))) }
        }
        group = cache.group(PromptKey(model, job.prompt, negative, job.w, job.h, job.loras.toList(), files, translate))
    }
    fun bindPrompt(prompt: String, negative: String) {
        val g = group ?: return
        val actual = prompt to negative
        if (g.actual != actual) { g.fields.clear(); g.actual = actual }
    }
    fun finish(success: Boolean) {
        status = null; stopped = null; group = null
        if (!success || (oneShot && !warming) || !enabled || memoryLow() || (!slot.ready && !hasAnyTextCache)) {
            MossCore.idleDsp()
            MossQte.powerIdle()
            clear()
        } else {
            state = if (slot.ready) State.READY else State.TEXT
            dspIdled = false
            idleSince = SystemClock.elapsedRealtime(); checkIdle()
        }
    }
    fun mossTranslation(source: String, compute: () -> Pair<String, String?>): Pair<String, String?> {
        if (enabled && options.cache && mossTransRev.isNotEmpty()) {
            val key = "$mossTransRev|$source"
            synchronized(mossTransCache) { mossTransCache[key] }?.let { status?.invoke(R.string.resident_text_hit); return it }
            val result = compute()
            result.second?.let {
                synchronized(mossTransCache) {
                    mossTransCache[key] = result.first to it
                    while (mossTransCache.size > 16) mossTransCache.remove(mossTransCache.keys.first())
                }
            }
            return result
        }
        return translation(compute)
    }
    fun putMossTranslation(plamoRev: String, source: String, english: String) {
        if (plamoRev.isEmpty() || english.isEmpty()) return
        val key = "$plamoRev|$source"
        synchronized(mossTransCache) {
            mossTransCache[key] = english to english
            while (mossTransCache.size > 16) mossTransCache.remove(mossTransCache.keys.first())
        }
    }
    fun hasMossTranslation(plamoRev: String, source: String): Boolean =
        plamoRev.isNotEmpty() && synchronized(mossTransCache) { mossTransCache.containsKey("$plamoRev|$source") }
    fun getMossTranslation(plamoRev: String, source: String): String? =
        if (plamoRev.isEmpty()) null else synchronized(mossTransCache) { mossTransCache["$plamoRev|$source"]?.first }
    fun translation(compute: () -> Pair<String, String?>): Pair<String, String?> {
        val g = group.takeIf { enabled } ?: return compute()
        g.translation?.let { status?.invoke(R.string.resident_text_hit); return it }
        val result = compute()
        result.second?.let { g.translation = result.first to it }
        return result
    }
    fun mossTextFeature(cacheKey: String, field: String, reportText: Boolean = true, compute: () -> Features): Features {
        if (!canCacheMossText) return features(field, reportText, compute)
        mossTextCache[cacheKey]?.let {
            if (reportText) { status?.invoke(R.string.resident_text_hit); Logs.add("  reused $field (decoupled)") }
            return it
        }
        if (reportText) status?.invoke(R.string.resident_encoding)
        val value = compute()
        if (enabled && options.cache && stopped?.invoke() != true) {
            mossTextCache[cacheKey] = value
            trimMossTextCache()
        }
        return value
    }
    fun hasMossTextFeature(cacheKey: String): Boolean =
        Thread.currentThread() === owner && mossTextCache.containsKey(cacheKey)
    fun cachedMossTextFeature(cacheKey: String): Features? =
        if (canCacheMossText) mossTextCache[cacheKey] else null
    fun putMossTextFeature(cacheKey: String, value: Features) {
        if (Thread.currentThread() !== owner || !enabled || !options.cache || stopped?.invoke() == true) return
        mossTextCache[cacheKey] = value
        trimMossTextCache()
    }
    fun <T> withoutEvict(block: () -> T): T {
        val prev = allowEvict
        allowEvict = false
        return try { block() } finally { allowEvict = prev }
    }
    fun putMossPrewarm(
        hostApp: Context,
        opts: ResidentOptions,
        qteKey: String,
        hidden: Features,
        refineKey: String? = null,
        refined: Features? = null,
        transKey: String? = null,
        trans: Pair<String, String>? = null
    ) {
        if (Thread.currentThread() !== owner || !opts.enabled || !opts.cache) return
        app = hostApp.applicationContext
        if (memoryLow()) return
        if (model.isNotEmpty() && model != "moss") return
        if (model.isEmpty()) {
            options = opts
            generation = epoch.get()
            fallback = false
            model = "moss"
        }
        mossTextCache[qteKey] = hidden
        if (refineKey != null && refined != null) mossTextCache[refineKey] = refined
        if (transKey != null && trans != null) {
            synchronized(mossTransCache) {
                mossTransCache[transKey] = trans
                while (mossTransCache.size > 16) mossTransCache.remove(mossTransCache.keys.first())
            }
        }
        trimMossTextCache()
        if (state == State.EMPTY && hasAnyTextCache) {
            state = State.TEXT
            idleSince = SystemClock.elapsedRealtime()
            checkIdle()
        }
    }
    fun borrowMossAux(dir: File): Pair<Engine.MossAux, Boolean>? {
        val file = File(dir, "moss_aux.f16")
        if (!file.isFile) return null
        if (enabled && Thread.currentThread() === owner) {
            val rev = "${file.absolutePath}:${file.length()}:${file.lastModified()}"
            mossAuxSlot?.takeIf { it.first == rev }?.let { return it.second to true }
            dropMossAux()
            val aux = Engine.mossAux(file) ?: return null
            mossAuxSlot = rev to aux
            return aux to true
        }
        return (Engine.mossAux(file) ?: return null) to false
    }
    fun features(field: String, reportText: Boolean = true, compute: () -> Features): Features {
        val g = group.takeIf { enabled }
        g?.fields?.get(field)?.let {
            if (reportText) { status?.invoke(R.string.resident_text_hit); Logs.add("  reused $field") }
            return it
        }
        if (enabled && reportText) status?.invoke(R.string.resident_encoding)
        val value = compute()
        if (g != null && enabled && stopped?.invoke() != true) {
            g.fields[field] = value; cache.trim()
            if (cache.size == 0) group = null
        }
        return value
    }
    fun vector(field: String, compute: () -> FloatArray) = features(field) { Features(compute(), 0) }.data
    fun mossModulations(time: Float, compute: (Float) -> Pair<FloatArray, FloatArray>): Pair<FloatArray, FloatArray> {
        if (!enabled || !options.cache || mossEngineRev.isEmpty() || Thread.currentThread() !== owner) return compute(time)
        val key = "$mossEngineRev:${time.toRawBits()}"
        mossModCache[key]?.let { return it }
        val value = compute(time)
        if (enabled && options.cache && stopped?.invoke() != true) {
            mossModCache[key] = value
            while (mossModCache.size > 64) mossModCache.remove(mossModCache.keys.first())
        }
        return value
    }
    fun open(kind: String, dir: File, rows: Int, blocks: Int, context: Int, set: File?, create: () -> AutoCloseable?): AutoCloseable? {
        if (Thread.currentThread() !== owner) return create()
        if (!enabled) { slot.drop(); return create() }
        val mode = Advanced.loraMode
        // A temporary bake is deleted at the end of the run and must never back a retained engine.
        if (set != null && mode != "run" && (model == "krea" || model == "anima")) { slot.drop(); return create() }
        val adapters = set?.let { LoraSet.tag(it) + LoraSet.dirs(it).map(::revision) }
        val key = DrawingKey(kind, revision(dir), rows, blocks, context, adapters, mode, Advanced.diagLog)
        if (slot.dropRecoveredFallback(key, MossCore::availableMb))
            Logs.add("moss core: memory recovered, retrying")
        val handle = slot.take(key) { status?.invoke(R.string.resident_loading); create() }
        if (slot.reused) { status?.invoke(R.string.resident_hit); Logs.add("  reused $model engine ($rows rows)") }
        return handle
    }
    fun park(handle: AutoCloseable?) {
        if (handle == null) return
        if (Thread.currentThread() !== owner) { handle.close(); return }
        slot.giveBack(handle, enabled && stopped?.invoke() != true && !memoryLow())
    }
    /** Release a parked drawing engine only. Decoding and upscaling never re-run delivery or saving. */
    fun beforeUpscale() {
        if (state == State.READY) {
            MossCore.idleDsp()
            MossQte.powerIdle()
        }
        if (state == State.READY && (memoryLow() || options.expired(SystemClock.elapsedRealtime() - idleSince))) clear()
    }
    fun makeRoom(): Boolean {
        if (!allowEvict || Thread.currentThread() !== owner || !slot.drop()) return false
        Engine.vdecDrop()
        if (state == State.READY) {
            if (hasAnyTextCache) state = State.TEXT else clear()
        }
        Logs.add("  released drawing engine for DSP space")
        return true
    }
    fun auxiliary(reset: () -> Unit = {}, call: () -> Int): Int {
        // Anima can encode on a second thread while the main worker opens its engine.
        if (Thread.currentThread() !== owner) return call()
        if (slot.ready && (!enabled || memoryLow())) makeRoom()
        val err = call()
        if (err == 0 || err == -99 || stopped?.invoke() == true) return err
        // First release any remaining static DSP weight mappings without evicting host RAM weights.
        if (slot.unmapParked()) {
            reset()
            val err2 = call()
            if (err2 == 0 || err2 == -99 || stopped?.invoke() == true) return err2
        }
        if (!makeRoom()) return err
        reset()
        return call()
    }
    class Stale(cause: Throwable) : RuntimeException(cause)
    fun failure(message: String): Nothing {
        if (enabled && slot.reused && stopped?.invoke() != true) throw Stale(IllegalStateException(message))
        error(message)
    }
    fun cold() {
        clear(); fallback = true
        Logs.add("  stale resident engine, retrying once without reuse")
        status?.invoke(R.string.resident_retry)
    }
}
