package dev.kroma.open

import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class MossV81Test {
    @get:Rule val tmp = TemporaryFolder()

    @Test fun engineKeySeparatesModesAndRejectsUnsupportedShapes() {
        fun kind(resident: Boolean = true, diag: Boolean = false, rows: Int = 1152,
                 soc: String = "SM8850", model: String = "25102RKBEC", fusion: Boolean = true) =
            MossCore.engineKind(resident, diag, rows, soc, model, fusion)
        assertEquals("moss-v81", kind())
        assertEquals("moss-core", kind(fusion = false))
        assertEquals("moss-core", kind(model = "different"))
        assertEquals("k2", kind(soc = "SM8550"))
        assertEquals("moss-v81", kind(rows = 1280))
        assertEquals("moss-v81", kind(rows = 2560))
        assertEquals("k2", kind(rows = 1280, fusion = false))
        assertEquals("k2", kind(rows = 1280, model = "other"))
        assertEquals("k2", kind(rows = 1280, soc = "SM8550"))
        assertEquals("k2", kind(rows = 1280, diag = true))
        assertEquals("k2", kind(rows = 1280, resident = false))
        for (rows in 0..4700) assertEquals(rows in 256..4608 && rows % 64 == 0, MossCore.supportedRows(rows))
        assertEquals("k2", kind(diag = true))
        assertEquals("k2", kind(resident = false))
        for (t in 1..128) assertEquals(1152, MossGen.rows(1024 + t))
        for (t in 129..256) assertEquals(1280, MossGen.rows(1024 + t))
        assertEquals("moss-v81", kind(rows = MossGen.rows(1024 + 257)))
        assertEquals("moss-v81", kind(rows = 4224))
        assertEquals("k2", kind(rows = 4672))
        assertEquals(1280, MossCore.reuseRows(1152))
        assertEquals(1280, MossCore.reuseRows(1280))
        assertEquals(2560, MossCore.reuseRows(2560))
        assertEquals(2624, MossCore.reuseRows(2624))
    }

    @Test fun q4NeedsEveryWeightAndNormIncludingMiddleLayers() {
        val sizes = mutableMapOf("qte_emb.bf16" to 2034237440L, "qte_norm.f32" to 16384L)
        for (i in 0 until 32) {
            sizes["qte_l$i.w"] = if (i % 4 == 3) 117964800L else 122830848L
            sizes["qte_l$i.f32"] = if (i % 4 == 3) 34816L else 164608L
        }
        assertTrue(MossQte.completeQ4 { sizes.getValue(it) })
        for (bad in sizes.keys) {
            assertFalse(bad, MossQte.completeQ4 { if (it == bad) 0L else sizes.getValue(it) })
            assertFalse(bad, MossQte.completeQ4 { sizes.getValue(it) - if (it == bad) 1 else 0 })
        }
        val bundle = tmp.newFolder("moss_bundle")
        val q4 = bundle.resolve("qte_q4").apply { mkdir() }
        q4.resolve("format.txt").writeText("q4")
        assertEquals(bundle.resolve("qte"), MossQte.resolveDir(bundle, true))
        assertEquals(bundle.resolve("qte"), MossQte.resolveDir(bundle, false))
    }

    @Test fun qteW5A8CopyRequiresEveryLayerAndKeepsTheExactPackedSizes() {
        assertEquals(143302656L, MossQte.w5LayerBytes(0))
        assertEquals(137625600L, MossQte.w5LayerBytes(3))
        val sizes = mutableMapOf("qte_emb.bf16" to 248320L * 4096 * 2, "qte_norm.f32" to 4096L * 4)
        for (i in 0 until 32) {
            sizes["qte_l$i.w"] = MossQte.w5LayerBytes(i)
            sizes["qte_l$i.f32"] = if (i % 4 != 3) 164608L else 34816L
        }
        assertTrue(MossQte.completeW5A8 { sizes.getValue(it) })
        for (bad in sizes.keys) {
            assertFalse(bad, MossQte.completeW5A8 { if (it == bad) 0L else sizes.getValue(it) })
            assertFalse(bad, MossQte.completeW5A8 { sizes.getValue(it) - if (it == bad) 1 else 0 })
        }
    }

    @Test fun encoderAndRefinerKeysAreIsolatedByRevisionAndPath() {
        val aux = tmp.newFolder("engine")
        val q4 = tmp.newFolder("qte_q4")
        val q8 = tmp.newFolder("qte")
        val ids = intArrayOf(10, 12, 3)
        fun key(dir: java.io.File, native: Boolean = true) = MossText.qteCacheKey(dir, ids, native)
        fun refine(k: String) = MossText.refineCacheKey(aux, k)
        val old = key(q4)
        assertNotEquals(refine(old), refine(key(q8)))
        assertNotEquals(refine(old), refine(key(q4, false)))
        q4.resolve("qte_l16.w").writeBytes(byteArrayOf(1))
        assertNotEquals(old, key(q4))
        val current = key(q4)
        val r = refine(current)
        aux.resolve("moss_aux.f16").writeBytes(byteArrayOf(1))
        assertNotEquals(r, refine(current))
        val withWeights = refine(current)
        aux.resolve("moss_aux.json").writeText("{}")
        assertNotEquals(withWeights, refine(current))
        assertEquals(current, key(q4))
    }

    @Test fun countersUseDspTimeAndDoNotAddNestedAttentionAgain() {
        val p = Engine.OpProf()
        p.addMoss(LongArray(29)); p.addMoss(LongArray(30)); assertNull(p.line())
        val s = LongArray(30)
        s[0] = 1360000; s[1] = 1435000; s[20] = 130000; s[24] = 620000
        s[25] = 30000; s[26] = 40000; s[27] = 180000; s[29] = 10000
        p.addMoss(s); p.addMoss(s)
        assertEquals("  dsp op avg/step: lin 0.62s · attn 0.13s (tr 0.03 sm 0.04) · hvx+other 0.42s · wait weights 0.18 post 0.01s", p.line())
    }

    @Test fun batchDiagnosticsAreDistinctFromStockTimings() {
        val session = MossCore.Session(0)
        longArrayOf(1200000, 1220000, 0, 7, 42, 20000, 7, 3, 3, 0, 42, 0, 0, 8192).copyInto(session.stats)
        val text = session.timing()
        assertTrue(text.contains("calls=7")); assertTrue(text.contains("batches=7"))
        assertTrue(text.contains("verified=42")); assertTrue(text.contains("vtcm_kb=8192"))
        assertFalse(text.contains("mapped_us="))
    }

    @Test fun performanceLogAcceptsOnlyTheDefinedNumericSchema() {
        for (e in MossPerf.Event.values()) {
            val data = LongArray(e.fields) { if (it % 2 == 0) Long.MIN_VALUE else Long.MAX_VALUE }
            val row = MossPerf.row(e, 42, data)
            assertTrue(row.matches(Regex("[A-Z]+(,-?[0-9]+)+\n")))
            assertEquals(e.fields + 2, row.trim().split(',').size)
            assertThrows(IllegalArgumentException::class.java) { MossPerf.row(e, 42, LongArray(e.fields + 1)) }
        }
        assertFalse(MossPerf.rotate(0, MossPerf.Event.START, 50))
        assertTrue(MossPerf.rotate(60000, MossPerf.Event.START, 50))
        assertFalse(MossPerf.rotate(60000, MossPerf.Event.STEP, 400))
        assertTrue(MossPerf.rotate(65500, MossPerf.Event.DONE, 70))
    }

    @Test fun commonPrefixLenTracksSharedTokens() {
        assertEquals(0, MossQte.commonPrefixLen(null, intArrayOf(1, 2, 3)))
        assertEquals(0, MossQte.commonPrefixLen(intArrayOf(9, 2), intArrayOf(1, 2, 3)))
        assertEquals(2, MossQte.commonPrefixLen(intArrayOf(1, 2, 9), intArrayOf(1, 2, 3, 4)))
        assertEquals(3, MossQte.commonPrefixLen(intArrayOf(1, 2, 3), intArrayOf(1, 2, 3)))
    }

    @Test fun coreDspRoomFitsAllFullResAndLongPromptRows() {
        val q4Bytes = 63700992L
        val w5a8Bytes = 74317824L
        val i8Bytes = 120324096L
        for (rows in listOf(1152, 1280, 1536, 2048, 2560, 4224, 4608)) {
            assertTrue("Q4 rows=$rows", MossCore.dspRoomFor(q4Bytes, rows) >= 42)
            assertTrue("W5A8 rows=$rows", MossCore.dspRoomFor(w5a8Bytes, rows) >= 40)
            assertTrue("INT8 rows=$rows", MossCore.dspRoomFor(i8Bytes, rows) >= 20)
        }
    }

    @Test fun resolutionTiersMatchTheMossOnePassAndTwoPassBadge() {
        for (tier in ResolutionTiers.all) for ((ratioIndex, size) in tier.sizes.withIndex()) {
            val (w, h) = size
            val rows = MossGen.rows((w / 16) * (h / 16) + 96)
            when (tier.key) {
                "512" -> assertTrue("${tier.key} ratio=$ratioIndex rows=$rows", rows <= 1280)
                "704" -> assertTrue("${tier.key} ratio=$ratioIndex rows=$rows", rows <= 2176)
                "768" -> assertTrue("${tier.key} ratio=$ratioIndex rows=$rows", rows <= 2560)
            }
        }
    }

    @Test fun coarseToFineShapesMatchThe704TierAndKeepFiniteLatents() {
        assertNull(MossGen.coarseShape(44, 44))
        for (i in 0 until 7) {
            val (hiW, hiH) = ResolutionTiers.size("768", i)!!
            val (loW, loH) = ResolutionTiers.size("704", i)!!
            val expected = if ((hiH / 16) * (hiW / 16) >= 2240) loH / 16 to loW / 16 else null
            assertEquals("tier ratio=$i", expected, MossGen.coarseShape(hiH / 16, hiW / 16))
            assertTrue((loH / 16) * (loW / 16) <= 1936)
        }
        assertEquals(44 to 44, MossGen.coarseShape(64, 64))
        val source = FloatArray(MossGen.C * 48 * 48) { 0.375f }
        val low = MossGen.areaDownsample(source, 48, 48, 44, 44)
        assertEquals(MossGen.C * 44 * 44, low.size)
        assertTrue(low.all { it.isFinite() && kotlin.math.abs(it - 0.375f) < 1e-5f })
        val high = MossGen.upsampleBilinear(low, 44, 44, 48, 48)
        assertEquals(source.size, high.size)
        assertTrue(high.all { it.isFinite() && kotlin.math.abs(it - 0.375f) < 1e-5f })
        val next = MossGen.flowRecompose(floatArrayOf(0f, 1f, -1f), floatArrayOf(1f, 0f, 0.5f), 0.25f)
        assertArrayEquals(floatArrayOf(0.25f, 0.75f, -0.625f), next, 1e-6f)
    }
}
