package dev.kroma.open

import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Optional host kernels; the session, model and DSP ABI remain owned by Kengine. */
internal object MossBridge {
    external fun pack(seq: ByteBuffer, image: FloatArray, bias: FloatArray?, text: FloatArray, tokens: Int): Boolean
    external fun head(seq: ByteBuffer, out: FloatArray, norm: FloatArray, mod: FloatArray): Boolean

    val ready by lazy {
        try {
            System.loadLibrary("mossbridge")
            selfTest()
        } catch (_: LinkageError) { false }
        catch (_: RuntimeException) { false }
    }

    // Exercise both JNI bindings on this CPU before using any real latent.
    private fun selfTest(): Boolean {
        val d = MossGen.D
        val seq = ByteBuffer.allocateDirect(4 * d * 4).order(ByteOrder.nativeOrder())
        val buf = seq.asFloatBuffer()
        val image = FloatArray(2 * d) { (it % 97 - 48) / 17f }
        val bias = FloatArray(d) { (it % 19 - 9) / 21f }
        val mod = FloatArray(2 * d) { (it % 37 - 18) / 13f }
        val text = FloatArray(d) { it.toFloat() }
        val out = FloatArray(image.size)
        buf.put(4 * d - 1, 1f)
        if (!pack(seq, image, bias, text, 1)) return false
        val expected = image.copyOf()
        if (!MossFast.applyBias(expected, bias)) return false
        buf.get(out)
        if (!out.contentEquals(expected)) return false
        for (i in text.indices) if (buf.get() != text[i]) return false
        while (buf.hasRemaining()) if (buf.get() != 0f) return false
        MossFast.head(expected, bias, mod)
        if (!head(seq, out, bias, mod) || !out.contentEquals(expected)) return false
        image[0] = Float.NaN
        return !pack(seq, image, null, text, 1)
    }
}
