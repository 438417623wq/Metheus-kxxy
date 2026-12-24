package dev.kroma.open

import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.util.Random

class MossFastTest {
    @get:Rule val tmp = TemporaryFolder()

    @Test fun coreRejectsUnsupportedAndIncompleteAdapters() {
        val folder = tmp.newFolder("adapter")
        fun pair(layer: Int, op: String, k: Int, n: Int, r: Int) {
            folder.resolve("layers.$layer.proj.$op.A.f16").writeBytes(ByteArray(2*k*r))
            folder.resolve("layers.$layer.proj.$op.B.f16").writeBytes(ByteArray(2*n*r))
        }
        assertFalse(MossCore.plainAdapter(folder))
        pair(0, "q", 3072, 3072, 128)
        pair(41, "ffn_down", 8192, 3072, 64)
        pair(15, "ffn_gate", 3072, 8192, 128)
        assertTrue(MossCore.plainAdapter(folder))
        pair(15, "ffn_gate", 3072, 8192, 129)
        assertFalse(MossCore.plainAdapter(folder))
        pair(15, "ffn_gate", 3072, 3072, 128)
        assertFalse(MossCore.plainAdapter(folder))
        pair(15, "ffn_gate", 3072, 8192, 128)
        folder.resolve("layers.0.proj.q.dora.f32").writeBytes(ByteArray(4))
        assertFalse(MossCore.plainAdapter(folder))
    }

    @Test fun coreTimingSeparatesNestedDspAndRpcTimes() {
        val session = MossCore.Session(0)
        longArrayOf(1200000, 1400000, 0, 42, 16, 44000).copyInto(session.stats)
        assertEquals(", reads=0, calls=42, rpc_ms=1400, mapped=16, mapped_us=2750, other_us=6000", session.timing())
        session.stats[4] = 0
        assertFalse(session.timing().contains("mapped_us"))
        session.close(); session.close()
    }

    @Test fun fusedHeadMatchesOldTwoPassResultBitForBit() {
        val random = Random(12225124L)
        val d = MossGen.D
        val norm = FloatArray(d) { random.nextFloat() * 2 }
        val mod = FloatArray(2 * d) { random.nextFloat() * 4 - 2 }
        for (rows in listOf(1, 3, 101, 1024)) {
            val x = FloatArray(rows * d) { if (it < d) 0f else random.nextGaussian().toFloat() }
            val expected = FloatArray(x.size)
            for (r in 0 until rows) {
                var s = 0.0
                for (c in 0 until d) { val v = x[r * d + c]; s += v * v }
                val scale = (1.0 / Math.sqrt(s / d + 1e-6)).toFloat()
                for (c in 0 until d) expected[r*d+c] = x[r*d+c] * scale * norm[c]
            }
            for (r in 0 until rows) for (c in 0 until d)
                expected[r*d+c] = expected[r*d+c] * (1f + mod[d+c]) + mod[c]
            MossFast.head(x, norm, mod)
            assertTrue("rows=$rows", expected.contentEquals(x))
        }
    }

    @Test fun biasIsAppliedOnceAndNonFiniteResultsFallBack() {
        val out = floatArrayOf(1f, -2f, 0f, 3f)
        assertTrue(MossFast.applyBias(out, floatArrayOf(0.5f, 2f)))
        assertTrue(MossFast.applyBias(out, null))
        assertArrayEquals(floatArrayOf(1.5f, 0f, 0.5f, 5f), out, 0f)
        assertFalse(MossFast.applyBias(floatArrayOf(Float.MAX_VALUE), floatArrayOf(Float.MAX_VALUE)))
        assertFalse(MossFast.applyBias(floatArrayOf(Float.NaN), null))
        assertFalse(MossFast.applyBias(floatArrayOf(Float.NEGATIVE_INFINITY), floatArrayOf(0f)))
    }

    @Test fun readAheadIsBoundedCancellableAndReadOnly() {
        assertEquals(0L, MossFast.budget(4000))
        assertEquals(128L shl 20, MossFast.budget(5632))
        assertEquals(256L shl 20, MossFast.budget(16000))
        val dir = tmp.newFolder("engine")
        val adapter = tmp.newFolder("adapter")
        val bytes = ByteArray(4096) { it.toByte() }
        val m = dir.resolve("weights_b0.f16").apply { writeBytes(bytes) }
        val a = adapter.resolve("layers.0.q.A.f16").apply { writeBytes(bytes) }
        assertEquals(0L, MossFast.warm(dir, listOf(adapter), 3000) { true })
        assertEquals(3000L, MossFast.warm(dir, listOf(adapter), 3000) { false })
        assertEquals(8192L, MossFast.warm(dir, listOf(adapter), 10000) { false })
        assertArrayEquals(bytes, m.readBytes()); assertArrayEquals(bytes, a.readBytes())
        assertEquals(0L, MossFast.warm(tmp.newFolder("empty"), emptyList(), 10000) { false })
    }
}
