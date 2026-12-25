package dev.kroma.open

import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class MossV81Test {
    @get:Rule val tmp = TemporaryFolder()

    @Test fun privateDecoderFollowsOnlyTheCheckedOutEngineAfterQ4MemoryFallback() {
        // Admission checks lengths only. Link one empty block across the 42 layers.
        fun layout(name: String, bytes: Long): java.io.File {
            val dir = tmp.newFolder(name)
            dir.resolve("moss.txt").writeText("moss")
            dir.resolve("format.txt").writeText(if (name == "i8") "i8" else "q4")
            if (name == "w5") dir.resolve("w4a8.txt").writeText("w5a8")
            fun layers(prefix: String, suffix: String, length: Long) {
                val first = dir.resolve("${prefix}_b0.$suffix")
                java.io.RandomAccessFile(first, "rw").use { it.setLength(length) }
                for (i in 1 until 42) java.nio.file.Files.createLink(
                    dir.resolve("${prefix}_b$i.$suffix").toPath(), first.toPath())
            }
            layers("weights", "f16", bytes)
            layers("params", "f32", (8L * 3072 + 256) * 4)
            return dir
        }
        val q4 = layout("q4", 63700992L)
        val i8 = layout("i8", 120324096L)
        val w5 = layout("w5", 74317824L)
        fun stock(dir: java.io.File, rows: Int = 1152, free: Long = 4351, keep: Int = 42, fusion: Boolean = true): Engine.K2 {
            val result = MossCore.open(dir, null, rows, free, keep, fusion) {}
            assertNull(result.session)
            return Engine.K2(0, result)
        }
        val slot = EngineSlot()
        val key = DrawingKey("moss-v81", "q4", 1152, 0, 0, null, "run", false)
        val first = slot.take(key) { stock(q4) } as Engine.K2
        assertTrue(first.decoderEligible)
        slot.giveBack(first, true)
        assertFalse(stock(i8).decoderEligible)
        assertFalse(stock(w5).decoderEligible)
        assertFalse(Engine.K2(0).decoderEligible) // stock or Klein bypasses MossCore.open
        val reused = slot.take(key) { error("unexpected reload") } as Engine.K2
        assertSame(first, reused)
        assertTrue(reused.decoderEligible)
        slot.giveBack(reused, true)
        val next = slot.take(key.copy(weights = "i8")) { stock(i8) } as Engine.K2
        assertFalse(next.decoderEligible)
        slot.clear()
        assertTrue(stock(q4, rows = 1280).decoderEligible)
        assertFalse(stock(q4, rows = 1536).decoderEligible)
        assertFalse(stock(q4, fusion = false).decoderEligible)
        assertFalse(stock(q4, free = 0).decoderEligible)
        assertFalse(stock(q4, keep = 39).decoderEligible)
        assertTrue(q4.resolve("params_b17.f32").delete())
        assertFalse(stock(q4).decoderEligible)
    }

    @Test fun onlySmallStandaloneQ4SessionsUseTheSmallerMemoryBudget() {
        fun minimum(bytes: Long = 63700992L, rows: Int = 1152, adapter: Boolean = false, fusion: Boolean = true) =
            MossCore.minimumAvailableMb(bytes, rows, adapter, fusion)
        assertEquals(4352L, minimum())
        assertEquals(4352L, minimum(rows = 1280))
        assertEquals(5200L, minimum(adapter = true))
        assertEquals(5200L, minimum(rows = 1536))
        assertEquals(5200L, minimum(fusion = false))
        assertEquals(5200L, minimum(bytes = 74317824L))
        assertEquals(6800L, minimum(bytes = 120324096L))
    }

    @Test fun calibrationBelongsToTheLoadedWeightsAdapterAndExactRowCount() {
        val dir = tmp.newFolder("engine")
        val adapter = tmp.newFolder("adapter")
        val set = LoraSet.write(tmp.newFile(".set.txt"), listOf(adapter to 1f))
        val loaded = MossCore.Calibration(dir, set)
        val key = loaded.key(1152)
        assertEquals(key, MossCore.Calibration(dir, set).key(1152))
        assertNotEquals(key, loaded.key(1280))
        adapter.resolve("layers.0.proj.q.A.f16").writeBytes(byteArrayOf(1))
        assertNotEquals(key, MossCore.Calibration(dir, set).key(1152))
        val plain = MossCore.Calibration(dir, null).key(1152)
        dir.resolve("weights_b12.f16").writeBytes(byteArrayOf(1))
        assertNotEquals(plain, MossCore.Calibration(dir, null).key(1152))
        assertEquals(key, loaded.key(1152))
    }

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

    @Test fun standaloneW5BlocksAreNeverRebakedEvenWithAMissingMarker() {
        val engine = tmp.newFolder("engine")
        engine.resolve("moss.txt").writeText("moss")
        val weights = engine.resolve("weights_b0.f16")
        weights.writeBytes(byteArrayOf(0))
        assertFalse(MossCore.packedW5(engine))
        engine.resolve("w4a8.txt").apply {
            writeText("w5a8\n")
            assertTrue(MossCore.packedW5(engine))
            assertTrue(delete())
        }
        java.io.RandomAccessFile(weights, "rw").use { it.setLength(74317824L) }
        assertTrue(MossCore.packedW5(engine))
        assertNull(MossCore.bake(engine, null, 2) { fail(it) })
        assertThrows(IllegalArgumentException::class.java) { Engine.openK2(engine, 1152) }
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
