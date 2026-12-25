package dev.kroma.open

import java.io.File

/** A preheated chat engine must have the same weights, adapter set and DSP mode as drawing. */
internal class MossEngineOptions(prefs: android.content.SharedPreferences, width: Int, height: Int) {
    val fast = Kxxy.mossFast(prefs)
    val requested = fast && prefs.getBoolean(Kxxy.MOSS_NATIVE, false)
    val native = requested && MossBridge.ready
    val full = native && (Kxxy.mossFullRes(prefs) || (width == 512 && height == 512)) && prefs.getBoolean(Kxxy.MOSS_CORE, false)
    val fusion = full && prefs.getBoolean(Kxxy.MOSS_V81, false)
    private val autoBake = Kxxy.mossAutoBake(prefs)
    private val int8 = Kxxy.mossInt8(prefs)
    private val w5 = Kxxy.mossW4a8(prefs)

    fun open(dir: File, rows: Int, set: File?, log: (String) -> Unit) =
        Engine.openK2(dir, rows, log = log, set = set, fullMoss = full, fusionV81 = fusion,
            autoBake = autoBake, int8Mode = int8, w4a8Mode = w5)

    fun cachedBake(dir: File, rows: Int, set: File?): File? {
        if (MossCore.packedW5(dir)) return null
        val kind = Engine.k2Kind(rows, full, fusion)
        val format = Engine.mossBakeFormat(kind, set, autoBake, int8, w5) ?: return null
        return MossCore.cachedBake(dir, set, format)
    }
}

/**
 * MOSS-Image (OpenMOSS, Apache 2.0): the 42 blocks on the DSP through the Krea path in MOSS
 * mode (kconv's weights_b<i>.f16 / params_b<i>.f32 with moss.txt), everything else here on the CPU from moss_aux.f16.
 *
 * The text encoder's last hidden state [T x 4096] comes in from outside. Then, once per prompt: the text refiner (a Linear and two
 * plain transformer blocks with biases), and per step: the time embedding and the modulations (shared by all blocks), the input layer on
 * the latent, the blocks, the output head. The sampler is [generateFlow]'s.
 */
class MossGen(private val dir: File, private val log: (String) -> Unit = {}) : AutoCloseable {
    companion object {
        const val D = 3072; const val H = 24; const val DH = 128; const val F = 8192; const val C = 128; const val TD = 4096
        internal fun coarseShape(gh: Int, gw: Int): Pair<Int, Int>? {
            if (gh <= 0 || gw <= 0 || gh.toLong() * gw < 2240L) return null
            val ratio = gw.toDouble() / gh
            val index = ResolutionTiers.all.first { it.key == "704" }.sizes.indices.minBy { i ->
                val (w, h) = ResolutionTiers.all.first { it.key == "704" }.sizes[i]
                kotlin.math.abs(kotlin.math.ln((w.toDouble() / h) / ratio))
            }
            val (w, h) = ResolutionTiers.size("704", index) ?: return null
            return h / 16 to w / 16
        }
        internal fun areaDownsample(x: FloatArray, gh: Int, gw: Int, toGh: Int, toGw: Int): FloatArray {
            require(gh > 0 && gw > 0 && toGh > 0 && toGw > 0 && x.size == C * gh * gw)
            val out = FloatArray(C * toGh * toGw)
            for (c in 0 until C) for (oy in 0 until toGh) {
                val y0 = oy.toDouble() * gh / toGh; val y1 = (oy + 1).toDouble() * gh / toGh
                for (ox in 0 until toGw) {
                    val x0 = ox.toDouble() * gw / toGw; val x1 = (ox + 1).toDouble() * gw / toGw
                    var sum = 0.0
                    for (iy in kotlin.math.floor(y0).toInt() until kotlin.math.ceil(y1).toInt()) {
                        val wy = (minOf(y1, iy + 1.0) - maxOf(y0, iy.toDouble())).coerceAtLeast(0.0)
                        for (ix in kotlin.math.floor(x0).toInt() until kotlin.math.ceil(x1).toInt()) {
                            val wx = (minOf(x1, ix + 1.0) - maxOf(x0, ix.toDouble())).coerceAtLeast(0.0)
                            sum += x[c * gh * gw + iy * gw + ix] * wx * wy
                        }
                    }
                    out[c * toGh * toGw + oy * toGw + ox] = (sum / ((y1 - y0) * (x1 - x0))).toFloat()
                }
            }
            return out
        }
        internal fun upsampleBilinear(x: FloatArray, fromGh: Int, fromGw: Int, gh: Int, gw: Int): FloatArray {
            require(fromGh > 0 && fromGw > 0 && gh > 0 && gw > 0 && x.size == C * fromGh * fromGw)
            val out = FloatArray(C * gh * gw)
            for (c in 0 until C) for (y in 0 until gh) {
                val fy = ((y + 0.5) * fromGh / gh - 0.5).coerceAtLeast(0.0)
                val y0 = fy.toInt().coerceAtMost(fromGh - 1); val y1 = (y0 + 1).coerceAtMost(fromGh - 1); val dy = fy - y0
                for (xx in 0 until gw) {
                    val fx = ((xx + 0.5) * fromGw / gw - 0.5).coerceAtLeast(0.0)
                    val x0 = fx.toInt().coerceAtMost(fromGw - 1); val x1 = (x0 + 1).coerceAtMost(fromGw - 1); val dx = fx - x0
                    val a = x[c * fromGh * fromGw + y0 * fromGw + x0]
                    val b = x[c * fromGh * fromGw + y0 * fromGw + x1]
                    val d = x[c * fromGh * fromGw + y1 * fromGw + x0]
                    val e = x[c * fromGh * fromGw + y1 * fromGw + x1]
                    out[c * gh * gw + y * gw + xx] = ((a * (1.0 - dx) + b * dx) * (1.0 - dy) + (d * (1.0 - dx) + e * dx) * dy).toFloat()
                }
            }
            return out
        }
        internal fun flowRecompose(den: FloatArray, noise: FloatArray, sigma: Float): FloatArray {
            require(den.size == noise.size && sigma.isFinite() && sigma in 0f..1f)
            return FloatArray(den.size) { (1f - sigma) * den[it] + sigma * noise[it] }
        }
        /**
         * The prompt as MOSS-Image's pipeline gives it to its text encoder: Qwen's chat template with the generation prompt and thinking on
         * ("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"), the four markers as their own ids. [tok] is a QwenTok
         * over Qwen3.5's vocabulary (qwen_vocab.txt / qwen_merges.txt from its tokenizer.json).
         */
        fun promptIds(tok: QwenTok, prompt: String): IntArray {
            val r = ArrayList<Int>()
            fun add(s: String) { tok.encode(s).forEach { r.add(it.toInt()) } }
            r.add(248045); add("user\n$prompt"); r.add(248046); add("\n"); r.add(248045); add("assistant\n"); r.add(248068); add("\n")
            return r.toIntArray()
        }
        /** the text encoder's hidden state for [prompt] (MossText: the tokenizer loaded ahead, the last prompt's result kept) */
        fun encode(qteDir: File, tokDir: File, prompt: String, log: (String) -> Unit = {}): Pair<FloatArray, Int> =
            MossText.hidden(qteDir, MossText.ids(tokDir, prompt), log)
        private var cachedVaeBn: Pair<String, Pair<FloatArray, FloatArray>>? = null
        private fun vaeBn(vae: File): Pair<FloatArray, FloatArray> {
            val f = File(vae, "vae_bn.json")
            val rev = "${f.absolutePath}:${f.length()}:${f.lastModified()}"
            synchronized(this) { cachedVaeBn?.takeIf { it.first == rev }?.let { return it.second } }
            val bn = org.json.JSONObject(f.readText())
            val meanArr = bn.getJSONArray("mean"); val stdArr = bn.getJSONArray("std")
            val mean = FloatArray(128) { meanArr.getDouble(it).toFloat() }
            val std = FloatArray(128) { stdArr.getDouble(it).toFloat() }
            return (mean to std).also { synchronized(this) { cachedVaeBn = rev to it } }
        }
        /** the release's latent step (batch-norm undone, 2 x 2 unpatchify: channel c * 4 + 2 py + px) and the DSP's decoder */
        fun decode(x0: FloatArray, gh: Int, gw: Int, vae: File, decoderEligible: Boolean = false): android.graphics.Bitmap {
            val (mean, std) = vaeBn(vae)
            val H = 2 * gh; val W = 2 * gw
            val tm = IntArray(32)
            // Try fused private v81 VAE (single-pass BN + unpatchify + HMX layout in C, persistent 7+1 crew + static weights) first.
            if (8 * maxOf(H, W) <= Engine.VDEC_WHOLE) {
                MossCore.vdecLatent(vae, x0, mean, std, gh, gw, decoderEligible, tm)?.let { px ->
                    Logs.add("  vae on v81 DSP: product ${tm[24] / 1000} (fill ${tm[29] / 1000}) norm ${tm[27] / 1000} add ${tm[28] / 1000} ms")
                    return android.graphics.Bitmap.createBitmap(px, 8 * W, 8 * H, android.graphics.Bitmap.Config.ARGB_8888)
                }
            }
            val n = gh * gw; val z = FloatArray(32 * H * W)
            for (c in 0 until 128) { val mu = mean[c]; val sd = std[c]; val c32 = c / 4; val py = (c / 2) % 2; val px = c % 2
                for (i in 0 until n) { val y = i / gw; val x = i % gw; z[(c32 * H + 2 * y + py) * W + 2 * x + px] = x0[c * n + i] * sd + mu } }
            Engine.vdecAny(vae, z, 32, H, W, tm)?.let { px -> Logs.add("  vae on the DSP: product ${tm[24] / 1000} (fill ${tm[29] / 1000}) norm ${tm[27] / 1000} add ${tm[28] / 1000} ms")
                Engine.nofp16Info()?.let { Logs.add("  $it (vae)") }
                return android.graphics.Bitmap.createBitmap(px, 8 * W, 8 * H, android.graphics.Bitmap.Config.ARGB_8888) }
            throw IllegalStateException("VAE on the DSP failed or its files (vdec.w) are missing")
        }
        /** FLUX.2's latent to RGB (ComfyUI's factors, in the model's batch-normalised space) */
        private val RGBF = floatArrayOf(
            0.0058f, 0.0113f, 0.0073f, 0.0495f, 0.0443f, 0.0836f, -0.0099f, 0.0096f, 0.0644f, 0.2144f, 0.3009f, 0.3652f,
            0.0166f, -0.0039f, -0.0054f, 0.0157f, 0.0103f, -0.0160f, -0.0398f, 0.0902f, -0.0235f, -0.0052f, 0.0095f, 0.0109f,
            -0.3527f, -0.2712f, -0.1666f, -0.0301f, -0.0356f, -0.0180f, -0.0107f, 0.0078f, 0.0013f, 0.0746f, 0.0090f, -0.0941f,
            0.0156f, 0.0169f, 0.0070f, -0.0034f, -0.0040f, -0.0114f, 0.0032f, 0.0181f, 0.0080f, -0.0939f, -0.0008f, 0.0186f,
            0.0018f, 0.0043f, 0.0104f, 0.0284f, 0.0056f, -0.0127f, -0.0024f, -0.0022f, -0.0030f, 0.1207f, -0.0026f, 0.0065f,
            0.0128f, 0.0101f, 0.0142f, 0.0137f, -0.0072f, -0.0007f, 0.0095f, 0.0092f, -0.0059f, 0.0000f, -0.0077f, -0.0049f,
            -0.0465f, -0.0204f, -0.0312f, 0.0095f, 0.0012f, -0.0066f, 0.0290f, -0.0034f, 0.0025f, 0.0220f, 0.0169f, -0.0048f,
            -0.0332f, -0.0457f, -0.0468f, -0.0085f, 0.0389f, 0.0609f, -0.0076f, 0.0003f, -0.0043f, -0.0111f, -0.0460f, -0.0614f)
        /** the live preview from a denoised estimate [128 x gh x gw]: per 32-channel latent cell, stretched to the picture's size */
        fun preview(x0: FloatArray, gh: Int, gw: Int): android.graphics.Bitmap {
            val n = gh * gw; val H = 2 * gh; val W = 2 * gw; val px = IntArray(H * W)
            fun u(f: Float) = ((f + 1f) * 127.5f).toInt().coerceIn(0, 255)
            for (i in 0 until n) for (py in 0..1) for (qx in 0..1) {
                var r = -0.0329f; var g = -0.0718f; var b = -0.0851f
                for (c in 0 until 32) { val v = x0[(c * 4 + 2 * py + qx) * n + i]; r += v * RGBF[c * 3]; g += v * RGBF[c * 3 + 1]; b += v * RGBF[c * 3 + 2] }
                px[(2 * (i / gw) + py) * W + 2 * (i % gw) + qx] = (0xFF shl 24) or (u(r) shl 16) or (u(g) shl 8) or u(b)
            }
            return android.graphics.Bitmap.createScaledBitmap(android.graphics.Bitmap.createBitmap(px, W, H, android.graphics.Bitmap.Config.ARGB_8888), 16 * gw, 16 * gh, true)
        }
        private var cachedShapes: Pair<String, HashMap<String, Pair<IntArray, Long>>>? = null
        internal fun loadShapes(dir: File): HashMap<String, Pair<IntArray, Long>> {
            val f = File(dir, "moss_aux.json")
            val rev = "${f.absolutePath}:${f.length()}:${f.lastModified()}"
            synchronized(this) {
                cachedShapes?.takeIf { it.first == rev }?.let { return it.second }
            }
            val map = HashMap<String, Pair<IntArray, Long>>()
            val js = org.json.JSONObject(f.readText()).getJSONObject("tensors")
            for (k in js.keys()) {
                val e = js.getJSONObject(k)
                val sh = e.getJSONArray("shape")
                map[k] = IntArray(sh.length()) { sh.getInt(it) } to e.getLong("offset")
            }
            synchronized(this) { cachedShapes = rev to map }
            return map
        }
        /** MOSS-Image's files on the phone (moss_bundle), by a download or put there */
        fun present(root: File) = File(root, "moss_bundle/engine/moss.txt").isFile && File(root, "moss_bundle/qte/qte_l0.w").isFile
        /** the rows the engine runs: its attention takes keys in chunks of the largest count of 32-row blocks up to 16 that divides
         *  the rows' blocks, and an odd chunk comes out wrong (4192 rows, 131 blocks: 80 % off) -- so the first length from n up
         *  whose chunk is even */
        fun rows(n: Int): Int {
            var l = (n + 63) / 64 * 64
            // a small even chunk fails too: 1088 rows (chunk 2) put one 32-row tile in three 10-17 % off; 1152 (chunk 12) is right.
            // And the softmax takes its blocks four at a time past the last one: 4032 rows (126 blocks, chunk 14) gave noise at 832x1216
            while (true) { val b = l / 32; val c = (16 downTo 1).first { b % it == 0 }; if (b % 4 == 0 && c >= 8) return l; l += 64 }
        }
    }
    private val auxPair = Resident.borrowMossAux(dir) ?: error("moss_aux.f16 missing in $dir")
    private val aux = auxPair.first
    private val auxOwnedByResident = auxPair.second
    private val shapes = loadShapes(dir)
    /** a vector (norm weight, bias) as floats */
    private val vecs = HashMap<String, FloatArray>()
    private fun vec(name: String): FloatArray = vecs.getOrPut(name) {
        val (sh, off) = shapes[name] ?: error("no $name"); val n = sh.fold(1) { a, b -> a * b }
        java.io.RandomAccessFile(File(dir, "moss_aux.f16"), "r").use { f ->
            val b = ByteArray(n * 2); f.seek(off); f.readFully(b)
            modelFp16(b) }
    }
    /** x [m x K] through the Linear [name] (its bias when there is one) */
    private fun lin(name: String, x: FloatArray, m: Int): FloatArray {
        val (sh, off) = shapes["$name.weight"] ?: error("no $name.weight")
        val boff = shapes["$name.bias"]?.second ?: -1L
        val N = sh[0]; val K = sh[1]
        return aux.linear(off, boff, N, K, x, m)
    }

    // Only the two per-step video projections are large enough to justify the existing K2/HMX
    // path. Its JNI operation is bias-free; add the original fp16 bias here, or fall back to the
    // established MossAux path if this model/engine cannot run the projection on HMX.
    private val hmxVideoDisabled = HashSet<String>()
    private val hmxVideoLogged = HashSet<String>()
    internal var engineOptions: MossEngineOptions? = null
    private val fast get() = engineOptions?.fast == true
    private val nativeHost get() = engineOptions?.native == true
    internal var teaCache = false
    internal var useQteRefine = true
    internal var useQteRefineCache = true
    internal var partialUnmap = true
    internal var pipelinePrefetch = true
    private var tokenBuffer: FloatArray? = null
    private var videoBuffer: FloatArray? = null
    private fun videoLin(name: String, x: FloatArray, m: Int,
                         pack: ((FloatArray, FloatArray?) -> Boolean)? = null): FloatArray {
        val (sh, off) = shapes["$name.weight"] ?: error("no $name.weight")
        val boff = shapes["$name.bias"]?.second ?: -1L
        val N = sh[0]; val K = sh[1]
        val engine = eng
        if (engine != null && m % 32 == 0 && name !in hmxVideoDisabled) {
            try {
                check(K % 32 == 0 && N % 64 == 0) { "unsupported HMX shape $N x $K" }
                val out = if (fast && name == "video_embedder") {
                    val dst = videoBuffer?.takeIf { it.size == m * N } ?: FloatArray(m * N).also { videoBuffer = it }
                    engine.linearInto(aux, off, N, K, x, m, dst)
                    dst
                } else if (nativeHost && name == "final_linear_video" && tokenBuffer?.size == m * N) {
                    // Input tokens are dead now. Never reuse the returned CFG velocity.
                    tokenBuffer!!.also { engine.linearInto(aux, off, N, K, x, m, it) }
                } else engine.linear(aux, off, N, K, x, m)
                val bias = shapes["$name.bias"]?.let { (bsh, _) ->
                    check(bsh.fold(1) { a, b -> a * b } == N) { "unexpected bias shape for $name" }
                    vec("$name.bias")
                }
                if (fast) check(pack?.invoke(out, bias) == true || MossFast.applyBias(out, bias)) { "non-finite projection" }
                else {
                    check(out.all { it.isFinite() }) { "HMX returned non-finite values" }
                    if (bias != null) for (r in 0 until m) for (c in 0 until N) out[r * N + c] += bias[c]
                    check(out.all { it.isFinite() }) { "HMX result plus bias is non-finite" }
                }
                if (hmxVideoLogged.add(name)) log("moss: $name ($K->$N) on HMX, $m rows")
                return out
            } catch (e: Exception) {
                if (hmxVideoDisabled.add(name)) log("moss: $name HMX unavailable (${e.message}), using CPU fallback")
            } catch (e: LinkageError) {
                if (hmxVideoDisabled.add(name)) log("moss: $name HMX entry point unavailable (${e.message}), using CPU fallback")
            }
        }
        return aux.linear(off, boff, N, K, x, m)
    }

    private fun rms(x: FloatArray, m: Int, n: Int, w: FloatArray?): FloatArray {
        val o = FloatArray(m * n)
        for (r in 0 until m) { var s = 0.0; for (c in 0 until n) { val v = x[r * n + c]; s += v * v }
            val k = (1.0 / Math.sqrt(s / n + 1e-6)).toFloat(); for (c in 0 until n) o[r * n + c] = x[r * n + c] * k * (w?.get(c) ?: 1f) }
        return o
    }
    private fun sigmoid(v: Float) = 1f / (1f + Math.exp(-v.toDouble()).toFloat())
    private fun situ(h: Float, g: Float) = (4f * Math.tanh(g / 4.0).toFloat() * sigmoid(g)) * (25f * Math.tanh(h / 25.0).toFloat())

    /** RoPE phases [n x 64] (axis * 16 + band) for 4-axis coordinates (r, f, h, w) per row */
    private fun phases(coords: Array<FloatArray>): FloatArray {
        val bands = FloatArray(16) { (1.0 / Math.pow(10000.0, it / 16.0)).toFloat() }
        val p = FloatArray(coords.size * 64)
        for ((i, c) in coords.withIndex()) for (a in 0 until 4) for (b in 0 until 16) p[i * 64 + a * 16 + b] = c[a] * bands[b]
        return p
    }
    /** the picture's rows (h, w) then the text's: the release's _RoPE.forward */
    private fun coords(gh: Int, gw: Int, t: Int): Array<FloatArray> =
        Array(gh * gw + t) { i -> if (i < gh * gw) floatArrayOf(0f, t.toFloat(), i / gw - (gh - 1) / 2f, i % gw - (gw - 1) / 2f) else floatArrayOf(0f, (i - gh * gw).toFloat(), 0f, 0f) }

    /** split-half rotation of each head of q [n x D] in place by phases [n x 64] */
    private fun rotate(q: FloatArray, n: Int, ph: FloatArray) {
        for (r in 0 until n) for (hh in 0 until H) { val o = r * D + hh * DH
            for (d in 0 until 64) { val a = q[o + d]; val b = q[o + d + 64]; val c = Math.cos(ph[r * 64 + d].toDouble()).toFloat(); val s = Math.sin(ph[r * 64 + d].toDouble()).toFloat()
                q[o + d] = a * c - b * s; q[o + d + 64] = b * c + a * s } }
    }

    /** the text refiner: hidden [t x 4096] -> [t x 3072] (text_embedder: proj, then two blocks with RoPE on the text rows alone) */
    fun refine(hidden: FloatArray, t: Int, gh: Int, gw: Int): FloatArray {
        val ph = phases(coords(gh, gw, t).copyOfRange(gh * gw, gh * gw + t))
        // the engine's refiner first (Linears on the DSP, the rest on 8 threads; 36.6 s on one 8 Gen 3 this way on the CPU), this one if it fails
        runCatching {
            val p = "text_embedder.blocks"; val ls = listOf("qkv", "proj", "ffn_up", "ffn_gate", "ffn_down")
            val names = listOf("text_embedder.proj") + (0..1).flatMap { b -> ls.map { "$p.$b.$it" } }
            val wo = LongArray(11) { shapes[names[it] + ".weight"]!!.second }; val bo = LongArray(11) { shapes[names[it] + ".bias"]?.second ?: -1L }
            val no = LongArray(8) { i -> shapes["$p.${i / 4}.${listOf("norm1", "q_norm", "k_norm", "norm2")[i % 4]}.weight"]!!.second }
            val out = FloatArray(t * D); val t0 = android.os.SystemClock.uptimeMillis()
            if (useQteRefine && MossQte.refine(File(dir, "moss_aux.f16"), hidden, t, wo, bo, no, ph, out, useQteRefineCache)) {
                log("moss: refiner on qte session, $t rows, ${android.os.SystemClock.uptimeMillis() - t0} ms"); return out
            }
            val r = Engine.mossRefine(aux, hidden, t, wo, bo, no, ph, out)
            if (r == 0 && out.all { it.isFinite() }) { log("moss: refiner on the engine, $t rows, ${android.os.SystemClock.uptimeMillis() - t0} ms"); return out }
            log("moss: engine refiner ${if (r == 0) "gave non-finite values" else "failed ($r)"}, the CPU path instead")
        }.onFailure { log("moss: engine refiner skipped (${it.message}), the CPU path instead") }
        var x = lin("text_embedder.proj", hidden, t)
        for (b in 0 until 2) {
            val p = "text_embedder.blocks.$b"
            val qkv = lin("$p.qkv", rms(x, t, D, vec("$p.norm1.weight")), t)
            val q = FloatArray(t * D); val k = FloatArray(t * D); val v = FloatArray(t * D)
            for (r in 0 until t) { System.arraycopy(qkv, r * 3 * D, q, r * D, D); System.arraycopy(qkv, r * 3 * D + D, k, r * D, D); System.arraycopy(qkv, r * 3 * D + 2 * D, v, r * D, D) }
            val qn = vec("$p.q_norm.weight"); val kn = vec("$p.k_norm.weight")
            fun headNorm(a: FloatArray, w: FloatArray) { for (r in 0 until t) for (hh in 0 until H) { val o = r * D + hh * DH; var s = 0.0
                for (d in 0 until DH) s += a[o + d] * a[o + d]; val m = (1.0 / Math.sqrt(s / DH + 1e-6)).toFloat(); for (d in 0 until DH) a[o + d] = a[o + d] * m * w[d] } }
            headNorm(q, qn); headNorm(k, kn); rotate(q, t, ph); rotate(k, t, ph)
            val att = FloatArray(t * D); val sc = FloatArray(t); val scale = 1f / Math.sqrt(DH.toDouble()).toFloat()
            for (hh in 0 until H) for (i in 0 until t) {
                var mx = -Float.MAX_VALUE
                for (j in 0 until t) { var s = 0f; for (d in 0 until DH) s += q[i * D + hh * DH + d] * k[j * D + hh * DH + d]; sc[j] = s * scale; if (sc[j] > mx) mx = sc[j] }
                var z = 0f; for (j in 0 until t) { sc[j] = Math.exp((sc[j] - mx).toDouble()).toFloat(); z += sc[j] }
                for (d in 0 until DH) { var s = 0f; for (j in 0 until t) s += sc[j] * v[j * D + hh * DH + d]; att[i * D + hh * DH + d] = s / z }
            }
            val o = lin("$p.proj", att, t); for (i in x.indices) x[i] += o[i]
            val y = rms(x, t, D, vec("$p.norm2.weight"))
            val up = lin("$p.ffn_up", y, t); val gate = lin("$p.ffn_gate", y, t)
            for (i in up.indices) up[i] = situ(up[i], gate[i])
            val dn = lin("$p.ffn_down", up, t); for (i in x.indices) x[i] += dn[i]
        }
        return x
    }

    /** the time embedding and both modulations for [t]: the blocks' [6 x D] (shift_a, scale_a, gate_a, shift_f, scale_f, gate_f) and
     *  the head's [2 x D] (shift, scale). */
    fun modulations(t: Float): Pair<FloatArray, FloatArray> {
        val half = 128; val e = FloatArray(256)
        for (i in 0 until half) { val ph = t.toDouble() * Math.pow(10000.0, -i.toDouble() / half); e[i] = Math.cos(ph).toFloat(); e[half + i] = Math.sin(ph).toFloat() }
        fun linO(name: String, x: FloatArray): FloatArray = lin(name, x, 1)
        val h1 = linO("time_embedding.0", e); for (i in h1.indices) h1[i] = h1[i] * sigmoid(h1[i])
        val time = linO("time_embedding.2", h1)
        return linO("shared_block_modulation", time) to linO("video_head_modulation", time)
    }

    private var eng: Engine.K2? = null; private var engRows = 0; private var ropeFor = ""
    internal val decoderEligible get() = eng?.decoderEligible == true
    /** Acquire on the drawing worker. Only ordinary file reads may overlap text encoding. */
    @Synchronized fun open(l: Int) {
        if (eng != null && engRows >= l) return
        val started = android.os.SystemClock.elapsedRealtime()
        Resident.park(eng); eng = null
        val options = engineOptions
        eng = (if (options != null) options.open(dir, l, loraSet, log) else Engine.openK2(dir, l, log = log, set = loraSet))
            ?: error(Engine.loraError ?: "the engine could not open $dir")
        engRows = l
        if (options?.full == true) log("moss core: active=" + (eng?.core != null))
        log("moss: acquire K2 including adapters "+ (android.os.SystemClock.elapsedRealtime() - started) + " ms")
        ropeFor = ""; bufs.forEach { Engine.freeDirect(it) }; bufs.clear(); seqB = buf(l.toLong() * D * 4); cosBB = buf(l.toLong() * 64 * 4); sinBB = buf(l.toLong() * 64 * 4); tvB = buf(6L * D * 4)
    }
    /** a LoRA set (LoraSet's file) the engine runs as it goes: the turbo's pair, and the user's own after it */
    var loraSet: File? = null
    private val bufs = ArrayList<java.nio.ByteBuffer>()
    private fun buf(bytes: Long) = Engine.direct(bytes).also { bufs.add(it) }
    /** the velocity for latent x [128 x gh x gw] at time [t] with the refined text [txt] (t rows); [mods] from [modulations] */
    fun velocity(x: FloatArray, gh: Int, gw: Int, txt: FloatArray, t: Int, mods: Pair<FloatArray, FloatArray>, onBlock: (Int) -> Unit = {},
                 rowsFor: Int = rows(gh * gw + t), prof: Engine.OpProf? = null): FloatArray {
        // [rowsFor]: the engine's length -- for CFG the longer text's, so both passes share one engine; the rows past this text are masked
        val n = gh * gw; val l = rowsFor
        open(l)
        val inputStart = android.os.SystemClock.elapsedRealtime()
        val tok = if (nativeHost) tokenBuffer?.takeIf { it.size == n * C }
            ?: FloatArray(n * C).also { tokenBuffer = it } else FloatArray(n * C)
        for (c in 0 until C) for (i in 0 until n) tok[i * C + c] = x[c * n + i]
        val seq = seqB!!.asFloatBuffer()
        val core = eng!!.core
        val direct = core?.takeIf { nativeHost && gh == 32 && gw == 32 && it.engineLabel == "Q4" }
        val directInput = direct != null && "video_embedder" !in hmxVideoDisabled && direct.packVideo(
            shapes.getValue("video_embedder.weight").second, seq, tok,
            shapes["video_embedder.bias"]?.let { vec("video_embedder.bias") }, txt, t)
        var packed = directInput
        val vid = if (directInput) null else {
            val image = videoLin("video_embedder", tok, n, if (!nativeHost) null else { data, bias ->
                MossBridge.pack(seqB!!, data, bias, txt, t).also { packed = it }
            })
            if (!packed) {
                seq.put(image); seq.put(txt, 0, t * D); while (seq.hasRemaining()) seq.put(0f); seq.rewind()
            }
            image
        }
        // the RoPE tables are the same every step: filled once per size and text length
        val ropeKey = "$gh x $gw x $t x $l"
        if (ropeKey != ropeFor) {
            val ph = phases(coords(gh, gw, t))
            val cosB = cosBB!!.asFloatBuffer(); val sinB = sinBB!!.asFloatBuffer()
            for (i in 0 until (n + t) * 64) { cosB.put(Math.cos(ph[i].toDouble()).toFloat()); sinB.put(Math.sin(ph[i].toDouble()).toFloat()) }
            while (cosB.hasRemaining()) { cosB.put(1f); sinB.put(0f) }
            ropeFor = ropeKey
        }
        val cosB = cosBB!!.asFloatBuffer(); val sinB = sinBB!!.asFloatBuffer()
        val m = mods.first; val tv = tvB!!.asFloatBuffer()
        for (k in intArrayOf(1, 0, 2, 4, 3, 5)) tv.put(m, k * D, D); tv.rewind()          // the engine's order: scale, shift, gate (pre, post)
        val blocksStart = android.os.SystemClock.elapsedRealtime()
        Engine.withProgress({ eng!!.progress() }, 42, onBlock, if (nativeHost) 250L else 100L) {
            eng!!.step(seq, tv, cosB, sinB, n + t, l, 0, 0)
        }
        val headStart = android.os.SystemClock.elapsedRealtime()
        val dspMs = if (core != null) {
            prof?.addMoss(core.stats)
            core.stats[0] / 1000
        } else prof?.add()?.let { Math.round(it * 1000) }
        val hd = mods.second; val nw = vec("final_norm_video.weight")
        val directHead = direct != null && "final_linear_video" !in hmxVideoDisabled &&
            "final_linear_video.bias" !in shapes && direct.projectHead(
                shapes.getValue("final_linear_video.weight").second, seq, nw, hd, tok)
        var fused = directHead
        val v = if (directHead) tok else {
            val out = if (fast && vid != null) vid else FloatArray(n * D)
            fused = nativeHost && out.size == n * D && MossBridge.head(seqB!!, out, nw, hd)
            if (!fused) { seq.rewind(); seq.get(out) }
            val y = if (fused) out else if (fast) {
                check(nw.size == D && out.size == n * D)
                MossFast.head(out, nw, hd)
                out
            } else {
                val normalized = rms(out, n, D, nw)
                for (i in 0 until n) for (c in 0 until D) normalized[i * D + c] = normalized[i * D + c] * (1f + hd[D + c]) + hd[c]
                normalized
            }
            videoLin("final_linear_video", y, n)
        }
        if (BuildConfig.MOSS_BENCH) {
            val headMs = GenStats.now() - headStart
            MossPerf.record(MossPerf.Event.STEP, blocksStart - inputStart, headStart - blocksStart,
                headMs, *(core?.stats ?: LongArray(36).also { it[0] = (dspMs ?: 0L) * 1000 }), l.toLong())
        }
        log("moss: blocks "+ (headStart - blocksStart) + " ms, output head "+ (android.os.SystemClock.elapsedRealtime() - headStart) + " ms" +
            ", input "+ (blocksStart - inputStart) + " ms, dsp "+ (dspMs ?: "n/a") + " ms, pack=" + packed + ", head=" + fused +
            (if (direct != null) ", direct_input=$directInput, direct_head=$directHead" else "") + core?.timing().orEmpty())
        val r = FloatArray(C * n); for (i in 0 until n) for (c in 0 until C) r[c * n + i] = v[i * C + c]
        return r
    }

    private var seqB: java.nio.ByteBuffer? = null; private var cosBB: java.nio.ByteBuffer? = null; private var sinBB: java.nio.ByteBuffer? = null; private var tvB: java.nio.ByteBuffer? = null

    /**
     * MOSS-Image as released (SFT or a fine-tune), flow matching x = (1 - s) x0 + s z with the model's output
     * v = z - x0 at time s * 1000, through the shared samplers ([FlowSampler], the denoised estimate x - s v) on [sig] (Sched.sigmas).
     * CFG above 1 runs the negative text too (its own hidden state [negHidden], [negT] rows): v = vu + cfg (v - vu).
     */
    fun generateFlow(hidden: FloatArray, t: Int, negHidden: FloatArray?, negT: Int, gh: Int, gw: Int, seed: Long, sig: DoubleArray, sampler: String,
                     cfg: Float, stop: () -> Boolean = { false }, onPreview: (FloatArray) -> Unit = {}, onStep: (Int, Int) -> Unit = { _, _ -> },
                     refineKey: String? = null, negRefineKey: String? = null, coarseStep: Boolean = false): FloatArray {
        val n = gh * gw; val useCfg = cfg > 1.0001f && negHidden != null
        var t0 = System.currentTimeMillis()
        val refineStart = GenStats.now()
        var refineCacheHit = refineKey != null
        val txt = if (refineKey != null) Resident.mossTextFeature(refineKey, "moss-refine") {
            refineCacheHit = false
            Features(refine(hidden, t, gh, gw), t)
        }.data
                  else Resident.vector("moss-refine") { refine(hidden, t, gh, gw) }
        val ntxt = if (useCfg) {
            if (negRefineKey != null) Resident.mossTextFeature(negRefineKey, "moss-negative-refine") {
                refineCacheHit = false
                Features(refine(negHidden, negT, gh, gw), negT)
            }.data
            else Resident.vector("moss-negative-refine") { refine(negHidden, negT, gh, gw) }
        } else null
        GenStats.record("refiner", refineStart)
        MossPerf.record(MossPerf.Event.REFINE, GenStats.now() - refineStart,
            if (refineCacheHit && (!useCfg || negRefineKey != null)) 1 else 0)
        log("  text refiner · ${(System.currentTimeMillis() - t0) / 1000.0}s")
        val l = rows(n + maxOf(t, if (useCfg) negT else 0))
        val rng = java.util.Random(seed)
        val x = FloatArray(C * n) { (rng.nextGaussian() * sig[0]).toFloat() }
        // 5.0: MOSS-Image's shift, used by dpmpp_2m_sde only, and only for a schedule that starts at 1 (Sched's never does)
        val fs = FlowSampler(sampler, sig, 0, { FloatArray(C * n) { rng.nextGaussian().toFloat() } }, 5.0)
        val prof = Engine.OpProf()
        var x0 = x
        val samplingStart = GenStats.now()
        val totalSteps = sig.size - 1
        var coarseShape = if (coarseStep && !useCfg && totalSteps >= 4) coarseShape(gh, gw) else null
        if (coarseShape != null) {
            open(l)
            // Dynamic row switching without reload requires MossCore; disable coarse step on stock K2.
            if (eng?.core == null) coarseShape = null
        }
        val useTea = teaCache && !useCfg && coarseShape == null && totalSteps >= 6
        var prevX: FloatArray? = null
        var prevMod: FloatArray? = null
        var prevV: FloatArray? = null
        var teaAcc = 0.0
        var teaConsec = 0
        var teaSkipped = 0
        val teaMaxSkips = totalSteps / 3
        for (i in 0 until totalSteps) {
            if (stop()) break
            // On the final DiT step, warm non-resident QTE weight pages into OS cache asynchronously
            // while DSP finishes the last step (~1.3s), cutting disk wait on the next different prompt.
            if (fast && pipelinePrefetch && Resident.enabled && i + 2 == sig.size) MossQte.adviseWeights()
            t0 = System.currentTimeMillis()
            val s = sig[i].toFloat(); val time = s * 1000f
            // These vectors depend on the model and time, not on the random latent.
            // Use the existing size-limited, model-versioned cache, never a step index.
            val mods = if (fast) Resident.mossModulations(time, ::modulations) else modulations(time)
            var skippedStep = false
            val v: FloatArray = if (i == 0 && coarseShape != null) {
                val (lowGh, lowGw) = coarseShape
                val lowX = areaDownsample(x, gh, gw, lowGh, lowGw)
                val lowRows = rows(lowGh * lowGw + t)
                val lowV = velocity(lowX, lowGh, lowGw, txt, t, mods, { b -> onStep(i, b) }, lowRows, prof)
                val lowDen = FloatArray(lowX.size) { lowX[it] - s * lowV[it] }
                val highDen = upsampleBilinear(lowDen, lowGh, lowGw, gh, gw)
                log("  moss coarse step: ${lowGw}x${lowGh} -> ${gw}x${gh}")
                FloatArray(C * n) { (x[it] - highDen[it]) / s }
            } else if (useTea && i in 1..(totalSteps - 3) && prevV != null && prevX != null && prevMod != null &&
                teaConsec == 0 && teaSkipped < teaMaxSkips) {
                var dx = 0.0; var bx = 0.0
                val px = prevX!!
                var idx = 0
                while (idx < x.size) {
                    dx += kotlin.math.abs(x[idx] - px[idx])
                    bx += kotlin.math.abs(px[idx])
                    idx += 4
                }
                var dm = 0.0; var bm = 0.0
                val pm = prevMod!!; val cm = mods.first
                idx = 0
                while (idx < cm.size) {
                    dm += kotlin.math.abs(cm[idx] - pm[idx])
                    bm += kotlin.math.abs(pm[idx])
                    idx += 8
                }
                val delta = dx / (bx + 1e-6) + 0.5 * (dm / (bm + 1e-6))
                teaAcc += delta
                if (teaAcc < 0.18) {
                    skippedStep = true
                    teaConsec++
                    teaSkipped++
                    onStep(i, 42)
                    log("  moss teacache: skipped step ${i + 1}/$totalSteps (delta=%.3f)".format(java.util.Locale.ROOT, teaAcc))
                    prevV!!
                } else {
                    teaAcc = 0.0
                    teaConsec = 0
                    velocity(x, gh, gw, txt, t, mods, { b -> onStep(i, if (useCfg) b / 2 else b) }, l, prof)
                }
            } else {
                teaAcc = 0.0
                teaConsec = 0
                velocity(x, gh, gw, txt, t, mods, { b -> onStep(i, if (useCfg) b / 2 else b) }, l, prof)
            }
            if (useTea && !skippedStep) {
                prevX = x.copyOf()
                prevMod = mods.first
                prevV = v
            }
            if (useCfg) { val vu = velocity(x, gh, gw, ntxt!!, negT, mods, { b -> onStep(i, 21 + b / 2) }, l, prof)
                for (k in v.indices) v[k] = vu[k] + cfg * (v[k] - vu[k]) }
            val den = FloatArray(C * n) { x[it] - s * v[it] }
            fs.step(x, den, i); x0 = if (i + 1 < totalSteps) den else x
            if (eng?.core != null && x.any { !it.isFinite() }) {
                log("moss core: invalid latent, retry stock")
                throw Resident.Stale(IllegalStateException("MOSS core non-finite latent"))
            }
            if (i + 1 < totalSteps) onPreview(den)
            log("  step ${i + 1}: ${(System.currentTimeMillis() - t0) / 1000.0}s" + (if (skippedStep) " (cached)" else "") + Logs.stats(x))
            // whether the engine ran on the INT8-only path (8s chips, or forced), as Anima's log says it
            if (i == 0) Engine.nofp16Info()?.let { log("  $it (dit)") }
        }
        val ditTag = eng?.core?.let { c ->
            val m = c.stats[4]
            if (m > 0L) "${c.engineLabel} $m/42" else c.engineLabel
        } ?: "stock"
        GenStats.record("dit", samplingStart, tag = ditTag)
        if (BuildConfig.MOSS_BENCH) {
            val format = when (eng?.core?.engineLabel) {
                "Q4" -> 4L
                "W5A8" -> 5L
                "INT8" -> 8L
                else -> 0L
            }
            MossPerf.record(MossPerf.Event.BACKBONE, format)
        }
        MossPerf.record(MossPerf.Event.DIT, GenStats.now() - samplingStart)
        prof.line()?.let(log)
        // The private 512 decoder can share the DSP address space with all 42 standalone Q4 weights.
        // Larger decodes and other formats release mappings according to the pixel budget.
        eng?.core?.unmapBeforeVae(partial = partialUnmap, pixels = (16 * gh) * (16 * gw))
        return x0
    }

    override fun close() { Resident.park(eng); eng = null; bufs.forEach { Engine.freeDirect(it) }; bufs.clear(); if (!auxOwnedByResident) aux.close() }
}

/**
 * MOSS-Image's text side kept between pictures: the Qwen3.5 tokenizer (250k entries, seconds to read) loaded from the moment the model
 * is chosen ([warm]), and the last prompt's hidden state, so the same prompt again costs nothing.
 */
object MossText {
    private var tokDir: File? = null; private var tok: QwenTok? = null; private var loading: Thread? = null
    private var lastKey = ""; private var last: MossTextEncoding? = null
    @Synchronized fun clear() { lastKey = ""; last = null }
    /** starts reading the tokenizer in the background (the model was just chosen) */
    @Synchronized fun warm(dir: File) {
        if (tokDir == dir && (tok != null || loading != null) || !File(dir, "qwen_vocab.txt").isFile) return
        tokDir = dir; tok = null
        loading = Thread { val t = runCatching { QwenTok(dir) }.getOrNull(); synchronized(this) { if (tokDir == dir) tok = t; loading = null } }.apply { isDaemon = true; start() }
    }
    private fun tokenizer(dir: File): QwenTok {
        warm(dir); loading?.join()
        return synchronized(this) { tok } ?: QwenTok(dir).also { synchronized(this) { tok = it } }
    }
    fun ids(dir: File, prompt: String): IntArray = MossGen.promptIds(tokenizer(dir), prompt)
    /** Token count of the chat header + fixed prompt prefix ("<|im_start|>user\n{fixed}, ") for causal prefix caching. */
    fun prefixTokenCount(dir: File, fixed: String): Int {
        val f = fixed.trim()
        if (f.isEmpty()) return 0
        return 1 + tokenizer(dir).encode("user\n$f, ").size
    }
    fun qteCacheKey(qteDir: File, ids: IntArray, fastQte: Boolean): String =
        qteCacheKey(revision(qteDir), ids, fastQte)
    fun qteCacheKey(revision: String, ids: IntArray, fastQte: Boolean): String =
        "qte|$fastQte|$revision|" + ids.joinToString(",")
    fun refineCacheKey(engDir: File, encoderKey: String): String {
        val f = File(engDir, "moss_aux.f16")
        val shapes = File(engDir, "moss_aux.json")
        return "ref|${f.absolutePath}:${f.length()}:${f.lastModified()}|${shapes.length()}:${shapes.lastModified()}|$encoderKey"
    }
    /** the encoder's output and the real backend/cache measurements for [ids] */
    internal fun hiddenDetailed(
        qteDir: File,
        ids: IntArray,
        log: (String) -> Unit = {},
        fastQte: Boolean = false,
        prefixHint: Int = 0,
        allowPrefixCache: Boolean = true,
        source: String = "direct",
        batchSize: Int = 1
    ): MossTextEncoding {
        val key = if (Resident.managesText) "" else qteCacheKey(qteDir, ids, fastQte)
        if (!Resident.managesText) synchronized(this) {
            if (key == lastKey) last?.let {
                log("  text encoder: the same prompt, kept")
                return it.copy(info = it.info.copy(source = "session"), cacheHit = true)
            }
        }
        val t0 = System.currentTimeMillis()
        val qte = if (fastQte) MossQte.encodeDetailed(qteDir, ids, log, prefixHint = prefixHint, allowPrefixCache = allowPrefixCache) else null
        val h = qte?.hidden ?: (Engine.openQte(qteDir) ?: error("the text encoder could not open $qteDir")).use { it.encode(ids) }
        val backend = if (qte != null) "qte" else if (fastQte) "engine_fallback" else "engine"
        val elapsed = System.currentTimeMillis() - t0
        log("  text encoder: ${ids.size} tokens · ${(System.currentTimeMillis() - t0) / 1000.0}s")
        val result = MossTextEncoding(h, ids.size, TextEncodeInfo(
            format = when (qteDir.name) { "qte_q4" -> "Q4"; "qte_w5a8" -> "W5A8"; else -> "Q8" },
            backend = backend,
            source = source,
            elapsedMs = elapsed,
            batchSize = batchSize,
            prefixEnabled = fastQte && allowPrefixCache,
            qte = qte?.stats
        ))
        if (!Resident.managesText) synchronized(this) { lastKey = key; last = result }
        return result
    }

    /** the encoder's output for callers that do not need detailed cache measurements */
    fun hidden(qteDir: File, ids: IntArray, log: (String) -> Unit = {}, fastQte: Boolean = false, prefixHint: Int = 0, allowPrefixCache: Boolean = true): Pair<FloatArray, Int> =
        hiddenDetailed(qteDir, ids, log, fastQte, prefixHint, allowPrefixCache).let { it.hidden to it.tokens }
}

internal data class MossTextEncoding(
    val hidden: FloatArray,
    val tokens: Int,
    val info: TextEncodeInfo,
    val cacheHit: Boolean = false
)
