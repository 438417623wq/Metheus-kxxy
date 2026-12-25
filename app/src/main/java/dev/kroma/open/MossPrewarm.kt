package dev.kroma.open

import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import java.io.File
import java.util.concurrent.atomic.AtomicLong

/**
 * Debounced background prompt pre-encoding for MOSS.
 * Runs exclusively on Resident's single image-worker so it never contends with
 * active drawing on the DSP, and runs with eviction disabled so it can never
 * drop the 42-block resident backbone.
 */
internal object MossPrewarm {
    const val DEBOUNCE_MS = 800L
    private val main = Handler(Looper.getMainLooper())
    private val seq = AtomicLong(0L)
    private var pending: Runnable? = null

    @Volatile private var activePrompt: String? = null
    @Volatile private var activeToken: Long = 0L
    @Volatile private var deferredPrompt: String? = null

    fun schedule(host: MainActivity, rawPrompt: String) {
        val token = seq.incrementAndGet()
        pending?.let { main.removeCallbacks(it) }
        pending = null
        // Abort any stale in-flight prewarm for a different prompt immediately.
        if (activePrompt != null && activePrompt != rawPrompt) {
            MossQte.abortPrewarm(true)
        }
        val text = rawPrompt.trim()
        if (text.isEmpty() || !Kxxy.mossPreencode(host.prefs) || host.prefs.getString("model", "") != "moss") {
            deferredPrompt = null
            return
        }
        if (host.running) {
            // Remember what the user typed during picture A so we can pre-encode it immediately after A finishes.
            deferredPrompt = rawPrompt
            return
        }
        deferredPrompt = null
        enqueue(host, rawPrompt, token, DEBOUNCE_MS)
    }

    /** Called on UI thread right after generate() clears running=false. */
    fun onGenerateFinished(host: MainActivity) {
        val next = deferredPrompt ?: return
        deferredPrompt = null
        if (host.running || !Kxxy.mossPreencode(host.prefs) || host.prefs.getString("model", "") != "moss") return
        val token = seq.incrementAndGet()
        enqueue(host, next, token, 0L)
    }

    private fun enqueue(host: MainActivity, rawPrompt: String, token: Long, delayMs: Long) {
        val task = Runnable {
            pending = null
            if (seq.get() != token || host.running || !Kxxy.mossPreencode(host.prefs)) return@Runnable
            if (host.prefs.getString("model", "") != "moss") return@Runnable
            val root = host.models.root
            if (!MossGen.present(root)) return@Runnable
            val appCtx = host.applicationContext
            val opts = ResidentOptions.read(host.prefs)
            val autoTranslate = host.prefs.getBoolean("auto_translate", true)
            val fastQte = Kxxy.mossQte(host.prefs)
            val preferQ4 = Kxxy.mossQteQ4(host.prefs)
            val engDir = Custom.engineDir(root, "moss") ?: File(root, "moss_bundle/engine")
            Resident.submit {
                runPrewarm(host, appCtx, root, engDir, rawPrompt, opts, autoTranslate, fastQte, preferQ4, token)
            }
        }
        pending = task
        if (delayMs <= 0L) main.post(task) else main.postDelayed(task, delayMs)
    }

    /** Called when user taps Generate. Keep matching in-flight prewarm; abort stale one. */
    fun beforeGenerate(nextPrompt: String?) {
        val cur = activePrompt
        if (cur != null && cur == nextPrompt) {
            // Let the matching prewarm finish on image-worker so Generate hits the cache directly.
            pending?.let { main.removeCallbacks(it) }
            pending = null
            return
        }
        cancel()
    }

    fun cancel() {
        seq.incrementAndGet()
        pending?.let { main.removeCallbacks(it) }
        pending = null
        deferredPrompt = null
        if (activePrompt != null) MossQte.abortPrewarm(true)
    }

    private fun runPrewarm(
        host: MainActivity,
        appCtx: android.content.Context,
        root: File,
        engDir: File,
        rawPrompt: String,
        opts: ResidentOptions,
        autoTranslate: Boolean,
        fastQte: Boolean,
        preferQ4: Boolean,
        token: Long
    ) {
        if (seq.get() != token || host.running || !opts.enabled || !opts.cache) return
        val b = File(root, "moss_bundle")
        val tokDir = File(b, "tok")
        val qteBase = MossQte.resolveDir(b, preferQ4)
        val qteDir = if (Kxxy.mossQteW5A8(host.prefs)) MossQte.prepareW5A8(qteBase, b) ?: qteBase else qteBase
        if (!File(qteDir, "qte_l0.w").isFile || !File(engDir, "moss_aux.f16").isFile) return

        activePrompt = rawPrompt
        activeToken = token
        MossQte.abortPrewarm(false)
        val started = SystemClock.elapsedRealtime()
        try {
            Resident.withoutEvict {
                var actualPrompt = rawPrompt
                var transKey: String? = null
                var transPair: Pair<String, String>? = null
                val translate = autoTranslate && Translator.lang(rawPrompt) != null
                if (translate) {
                    if (seq.get() != token) return@withoutEvict
                    val plamoRev = revision(File(root, "plamo"))
                    transKey = "$plamoRev|$rawPrompt"
                    val en = Resident.getMossTranslation(plamoRev, rawPrompt)
                        ?: Translator.translate(host, root, rawPrompt) { /* quiet prewarm */ }
                    if (seq.get() != token) return@withoutEvict
                    if (en != null) {
                        actualPrompt = en
                        transPair = en to en
                    }
                }
                if (seq.get() != token) return@withoutEvict
                val ids = MossText.ids(tokDir, actualPrompt)
                val qteKey = MossText.qteCacheKey(qteDir, ids, fastQte)
                val refKey = MossText.refineCacheKey(engDir, qteKey)
                // A queued prompt may already have hidden states from a batch. Only refine those states.
                val hidFeat = Resident.cachedMossTextFeature(qteKey) ?: run {
                    val allowPrefix = Kxxy.mossQtePrefix(host.prefs)
                    val prefix = if (allowPrefix && !translate) MossText.prefixTokenCount(tokDir, host.fixedPrompt("moss")) else 0
                    val encoded = MossText.hiddenDetailed(qteDir, ids, { Logs.add("  prewarm: $it") },
                        fastQte = fastQte, prefixHint = prefix, allowPrefixCache = allowPrefix, source = "prewarm")
                    Features(encoded.hidden, encoded.tokens, textInfo = encoded.info)
                }
                if (seq.get() != token) return@withoutEvict
                val refFeat = Resident.cachedMossTextFeature(refKey) ?: runCatching {
                    MossGen(engDir) { /* quiet */ }.use { g ->
                        g.useQteRefine = Kxxy.mossQteRefine(host.prefs)
                        g.useQteRefineCache = Kxxy.mossQteRefineCache(host.prefs)
                        Features(g.refine(hidFeat.data, hidFeat.tokens, 32, 32), hidFeat.tokens)
                    }
                }.getOrNull()
                if (seq.get() != token) return@withoutEvict
                Resident.putMossPrewarm(
                    appCtx, opts, qteKey, hidFeat,
                    refineKey = if (refFeat != null) refKey else null,
                    refined = refFeat,
                    transKey = transKey,
                    trans = transPair
                )
                Logs.add("moss prewarm: ready (${hidFeat.tokens} tokens, ${SystemClock.elapsedRealtime() - started} ms)")
            }
        } catch (_: Throwable) {
            // Prewarm is best-effort and must never disturb the user or fail generation.
        } finally {
            MossQte.abortPrewarm(false)
            if (activeToken == token) {
                activePrompt = null
                activeToken = 0L
            }
        }
    }
}
