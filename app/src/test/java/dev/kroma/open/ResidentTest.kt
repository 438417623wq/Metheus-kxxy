package dev.kroma.open

import android.app.ActivityManager
import android.view.View
import android.view.ViewGroup
import android.widget.Switch
import android.widget.TextView
import java.io.File
import java.util.concurrent.FutureTask
import java.util.concurrent.TimeUnit
import org.junit.Assert.*
import org.junit.Before
import org.junit.After
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config

private class Handle : AutoCloseable {
    var closes = 0
    override fun close() { closes++ }
}

class ResidentTest {
    private val key = DrawingKey("k2", "engine", 1024, 0, 0, null, "run", false)
    private fun prompt(s: String) = PromptKey("moss", s, "", 512, 512, emptyList(), emptyList(), false)

    @Test fun onlyIdleHandlesMayBeEvicted() {
        val slot = EngineSlot(); val h = Handle()
        assertSame(h, slot.take(key) { h }); assertFalse(slot.reused)
        assertFalse(slot.drop()); assertEquals(0, h.closes)
        slot.giveBack(h, true)
        assertSame(h, slot.take(key) { error("unexpected reopen") }); assertTrue(slot.reused)
        slot.giveBack(h, false); assertFalse(slot.ready)
        slot.clear(); assertEquals(1, h.closes)
    }
    @Test fun changedEngineOrAdaptersCloseTheOldHandleFirst() {
        for (next in listOf(key.copy(rows = 512), key.copy(adapters = "a 0.5"), key.copy(weights = "custom"),
                key.copy(mode = "bake"), key.copy(kind = "anima"), key.copy(diagnostic = true))) {
            val slot = EngineSlot(); val h = Handle()
            slot.take(key) { h }; slot.giveBack(h, true)
            assertNull(slot.take(next) { assertEquals(1, h.closes); null })
            slot.clear(); assertEquals(1, h.closes)
        }
    }
    @Test fun recentFiveGroupsAndByteBudget() {
        val cache = PromptCache(64)
        val first = cache.group(prompt("1")); val second = cache.group(prompt("2"))
        for (n in 3..5) cache.group(prompt(n.toString()))
        assertSame(first, cache.group(prompt("1")))
        cache.group(prompt("6")); assertEquals(5, cache.size)
        assertNotSame(second, cache.group(prompt("2")))
        cache.group(prompt("7")).fields["sdxl"] = Features(FloatArray(10), 1, FloatArray(7))
        cache.trim(); assertEquals(0, cache.size)
    }
    @Test fun invalidationIncludesChangedInputAndFiles() {
        val p = prompt("day"); val cache = PromptCache(2048)
        val group = cache.group(p)
        listOf(p.copy(source = "night"), p.copy(negative = "rain"), p.copy(width = 1024),
            p.copy(adapters = listOf("sky" to 70)), p.copy(files = listOf("new")), p.copy(translate = true))
            .forEach { assertNotSame(group, cache.group(it)) }
    }
    @Test fun timeoutUsesIdleTimeAndAlwaysHasNoDeadline() {
        val options = ResidentOptions(true, true, 10)
        assertFalse(options.expired(599999)); assertTrue(options.expired(600000))
        assertFalse(options.copy(minutes = 0).expired(Long.MAX_VALUE))
    }
}

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], qualifiers = "zh-rCN-w384dp-h834dp-mdpi")
class ResidentIntegrationTest {
    private lateinit var host: MainActivity
    private lateinit var root: File
    private val job = MainActivity.Job("天空", 8, 1L, 512, 512, "moss")
    private fun worker(block: () -> Unit) {
        val result = FutureTask<Unit> { block() }
        Resident.submit { result.run() }
        result.get(10, TimeUnit.SECONDS)
    }
    private fun memory(mb: Long) {
        shadowOf(host.applicationContext.getSystemService(ActivityManager::class.java)).setMemoryInfo(
            ActivityManager.MemoryInfo().apply { availMem = mb shl 20; threshold = 256L shl 20 })
    }
    @Before fun setup() {
        host = Robolectric.buildActivity(MainActivity::class.java).get()
        Lang.load(host); Lang.set(host, "zh"); Advanced.init(host)
        host.statusTv = TextView(host); host.loraModel = "moss"
        host.prefs.edit().clear().putBoolean(Kxxy.ENABLED, true).putBoolean(ResidentOptions.ON, true).apply()
        root = host.cacheDir.resolve("residency").apply { mkdirs() }
        memory(6144)
    }
    @After fun cleanup() { Resident.release(); worker {} }
    private fun View.all(): Sequence<View> = sequence {
        yield(this@all)
        if (this@all is ViewGroup) for (i in 0 until childCount) yieldAll(getChildAt(i).all())
    }
    private fun begin(j: MainActivity.Job = job) {
        Resident.begin(host); Resident.prepare(root, j, "negative", true); Resident.bindPrompt(j.prompt, "negative")
    }
    private fun take(set: File? = null, create: () -> AutoCloseable = { Handle() }) =
        Resident.open("k2", root, 1280, 0, 0, set, create)!!

    @Test fun littleEndianFp16DecodesEveryPatternIncludingSignedZeros() {
        val words = java.nio.ByteBuffer.allocate(2 * 65536).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        for (i in 0..65535) words.putShort(i.toShort())
        val result = modelFp16(words.array())
        assertEquals(65536, result.size)
        for (i in result.indices) {
            val sign = if (i and 0x8000 == 0) 1f else -1f
            val exp = (i shr 10) and 31
            val frac = i and 1023
            val magnitude = when {
                exp == 0 -> Math.scalb(frac.toFloat(), -24)
                exp < 31 -> Math.scalb((1024 + frac).toFloat(), exp - 25)
                frac == 0 -> Float.POSITIVE_INFINITY
                else -> Float.NaN
            }
            assertEquals((sign * magnitude).toBits(), result[i].toBits())
        }
    }

    @Test fun mossAccelerationFollowsMasterAndRemembersItsOwnSwitch() {
        val panel = host.kxxySettings(View(host)) {}
        val fast = panel.all().filterIsInstance<Switch>().single { it.text == "MOSS 加速" }
        val native = panel.all().filterIsInstance<Switch>().single { it.text == "MOSS 原生加速" }
        val core = panel.all().filterIsInstance<Switch>().single { it.text == "MOSS 主干加速" }
        val fusion = panel.all().filterIsInstance<Switch>().single { it.text == "v81 融合内核" }
        val q4 = panel.all().filterIsInstance<Switch>().single { it.text == "Q4 文本编码副本" }
        val qte = panel.all().filterIsInstance<Switch>().single { it.text == "文本编码加速" }
        val pre = panel.all().filterIsInstance<Switch>().single { it.text == "提示词预加速" }
        assertTrue(qte.isChecked); assertFalse(pre.isChecked)
        assertFalse(core.isEnabled); assertFalse(core.isChecked)
        assertFalse(fusion.isEnabled); assertFalse(fusion.isChecked)
        assertFalse(q4.isChecked); q4.performClick(); assertTrue(Kxxy.mossQteQ4(host.prefs))
        assertFalse(native.isChecked); assertTrue(native.isEnabled)
        native.performClick(); assertTrue(host.prefs.getBoolean(Kxxy.MOSS_NATIVE, false))
        assertTrue(core.isEnabled); core.performClick(); assertTrue(host.prefs.getBoolean(Kxxy.MOSS_CORE, false))
        assertTrue(fusion.isEnabled); fusion.performClick(); assertTrue(host.prefs.getBoolean(Kxxy.MOSS_V81, false))
        core.performClick(); assertFalse(fusion.isEnabled)
        core.performClick(); assertTrue(fusion.isEnabled); assertTrue(fusion.isChecked)
        assertTrue(fast.isChecked); assertTrue(Kxxy.mossFast(host.prefs))
        fast.performClick(); assertFalse(Kxxy.mossFast(host.prefs))
        assertFalse(native.isEnabled); assertFalse(core.isEnabled)
        assertFalse(fusion.isEnabled)
        fast.performClick(); assertTrue(Kxxy.mossFast(host.prefs))
        assertTrue(native.isEnabled); assertTrue(native.isChecked)
        assertTrue(core.isEnabled); assertTrue(core.isChecked)
        assertTrue(fusion.isEnabled); assertTrue(fusion.isChecked)
        native.performClick(); assertFalse(host.prefs.getBoolean(Kxxy.MOSS_NATIVE, true))
        assertFalse(core.isEnabled)
        assertFalse(fusion.isEnabled)
        host.prefs.edit().putBoolean(Kxxy.ENABLED, false).apply()
        assertFalse(Kxxy.mossFast(host.prefs))
        assertFalse(Kxxy.mossQteQ4(host.prefs))
    }

    @Test fun mossModulationCacheTracksScheduleModelAndUserPreference() = worker {
        var calls = 0
        fun get(time: Float) = Resident.mossModulations(time) {
            calls++
            floatArrayOf(it) to floatArrayOf(-it)
        }
        begin()
        val a = get(1000f)
        Resident.finish(true)
        begin(job.copy(seed = 55L))
        val b = get(1000f)
        assertSame(a.first, b.first); assertSame(a.second, b.second)
        assertNotSame(b.first, get(999.99f).first)
        assertEquals(2, calls)
        Resident.finish(true)
        root.resolve("moss_bundle/engine").apply { mkdirs() }.resolve("moss_aux.f16").writeBytes(byteArrayOf(1))
        begin()
        assertNotSame(a.first, get(1000f).first)
        Resident.finish(true)
        host.prefs.edit().putBoolean(ResidentOptions.CACHE, false).apply()
        begin()
        assertNotSame(get(1000f).first, get(1000f).first)
        Resident.finish(true)
    }

    @Test fun switchesDurationAndMasterWorkInChinese() {
        host.prefs.edit().clear().apply()
        assertEquals(ResidentOptions(false, true, 10), ResidentOptions.read(host.prefs))
        val panel = host.kxxySettings(View(host)) {}
        val controls = panel.all().filterIsInstance<Switch>().toList()
        val master = controls.first(); master.performClick()
        val on = controls.single { it.contentDescription == "模型常驻" }; on.performClick()
        val cache = controls.single { it.text == "提示词缓存" }
        assertTrue(cache.isChecked); assertTrue(ResidentOptions.read(host.prefs).enabled)
        val labels = panel.all().filterIsInstance<TextView>().map { it.text.toString() }.toList()
        assertTrue("10 分钟" in labels); assertTrue("立即释放模型" in labels)
        cache.performClick(); assertFalse(ResidentOptions.read(host.prefs).cache)
        master.performClick(); assertFalse(ResidentOptions.read(host.prefs).enabled)
        assertFalse(host.kxxy().fixed)
    }
    @Test fun reuseAcrossRunsAndChangedPrompt() = worker {
        begin(); val h = take() as Handle
        val value = Resident.vector("moss") { floatArrayOf(1f) }
        Resident.vector("moss-negative") { floatArrayOf(2f) }
        Resident.vector("moss-refine") { floatArrayOf(3f) }
        Resident.translation { "sky" to "sky" }
        Resident.park(h); Resident.finish(true); assertEquals(Resident.State.READY, Resident.state)
        begin(job.copy(seed = 2, steps = 5))
        assertSame(value, Resident.vector("moss") { error("encoded twice") })
        assertEquals(2f, Resident.vector("moss-negative") { error("encoded twice") }.single())
        assertEquals(3f, Resident.vector("moss-refine") { error("refined twice") }.single())
        assertEquals("sky", Resident.translation { error("translated twice") }.first)
        assertSame(h, take()); Resident.park(h); Resident.finish(true)
        begin(job.copy(prompt = "海洋")); assertNotSame(value, Resident.vector("moss") { floatArrayOf(4f) })
        assertSame(h, take()); Resident.park(h); Resident.finish(false)
        assertEquals(1, h.closes); assertEquals(Resident.State.EMPTY, Resident.state)
    }
    @Test fun releaseDuringDrawingDefersCloseUntilReturn() = worker {
        begin(); val h = take() as Handle
        Resident.release(); assertEquals(0, h.closes)
        Resident.park(h); Resident.finish(true); assertEquals(1, h.closes)
        assertEquals(Resident.State.EMPTY, Resident.state)
    }
    @Test fun retryDecodeOnceAndKeepCachedText() = worker {
        begin(); val h = take() as Handle
        Resident.vector("moss") { floatArrayOf(1f) }; Resident.park(h)
        var calls = 0; var resets = 0
        assertEquals(0, Resident.auxiliary({ resets++ }) { if (++calls == 1) -3 else 0 })
        assertEquals(2, calls); assertEquals(1, resets); assertEquals(1, h.closes)
        Resident.finish(true); assertEquals(Resident.State.TEXT, Resident.state)
    }
    @Test fun staleEngineIsRetriedOnlyOnceAndCancelNeverRetries() = worker {
        begin(); val h = take() as Handle; Resident.park(h); Resident.finish(true)
        begin(); assertSame(h, take())
        assertThrows(Resident.Stale::class.java) { Resident.failure("driver") }
        Resident.park(h); Resident.cold(); assertEquals(1, h.closes)
        assertThrows(IllegalStateException::class.java) { Resident.failure("driver") }
        Resident.finish(false)
        begin(); val fresh = take() as Handle; Resident.park(fresh)
        var calls = 0
        assertEquals(-99, Resident.auxiliary { calls++; -99 }); assertEquals(1, calls)
        Resident.finish(false); assertEquals(1, fresh.closes)
    }
    @Test fun lowMemoryAndDifferentAdapterStrengthEvict() = worker {
        val dir = File(root, "turbo8").apply { mkdirs() }
        val set = LoraSet.write(File(root, ".set.txt"), listOf(dir to 1f))
        begin(); val old = take(set) as Handle; Resident.park(old); Resident.finish(true)
        LoraSet.write(set, listOf(dir to 0.5f))
        begin(); val next = take(set) as Handle; assertEquals(1, old.closes)
        Resident.park(next); Resident.finish(true); memory(512); begin()
        assertEquals(1, next.closes); assertFalse(Resident.enabled); Resident.finish(true)
    }
    @Test fun differentFamilyReleasesAndTextOnlyStateIsHonest() = worker {
        begin(); val h = take() as Handle; Resident.park(h); Resident.finish(true)
        begin(job.copy(model = "sdxl")); assertEquals(1, h.closes)
        Resident.features("sdxl") { Features(floatArrayOf(2f), 3, floatArrayOf(5f)) }
        Resident.finish(true); assertEquals(Resident.State.TEXT, Resident.state)
        begin(); Resident.finish(true); assertEquals(Resident.State.EMPTY, Resident.state)
    }
    @Test fun disabledCacheNeverReusesPromptOrTranslation() = worker {
        host.prefs.edit().putBoolean(ResidentOptions.CACHE, false).apply()
        var calls = 0
        repeat(2) {
            begin(); Resident.translation { calls++; "sky" to "sky" }
            Resident.vector("moss") { calls++; floatArrayOf(2f) }
            Resident.park(take()); Resident.finish(true)
        }
        assertEquals(4, calls); assertEquals(Resident.State.READY, Resident.state)
    }
    @Test fun realReleaseButtonClearsIdleEngineAndMasterDisablesReuse() {
        val h = Handle()
        worker { begin(); Resident.park(take { h }); Resident.finish(true) }
        val panel = host.kxxySettings(View(host)) {}
        val release = panel.all().filterIsInstance<TextView>().single { it.text == "立即释放模型" }
        assertTrue(release.isEnabled); release.performClick(); worker {}
        assertEquals(1, h.closes); assertEquals(Resident.State.EMPTY, Resident.state)
        val next = Handle()
        worker { begin(); Resident.park(take { next }); Resident.finish(true) }
        panel.all().filterIsInstance<Switch>().first().performClick(); worker {}
        assertEquals(1, next.closes); assertFalse(ResidentOptions.read(host.prefs).enabled)
    }
    @Test fun changingActualTranslationInvalidatesFeatures() = worker {
        begin(); Resident.vector("moss") { floatArrayOf(5f) }
        Resident.bindPrompt("different", "negative")
        assertEquals(9f, Resident.vector("moss") { floatArrayOf(9f) }.single())
        Resident.finish(false)
    }
    @Test fun decoupledMossCachesSurvivePromptChangeAndPrewarmNeverEvicts() = worker {
        begin(); val h = take() as Handle
        var modCalls = 0
        val m1 = Resident.mossModulations(500f) { modCalls++; floatArrayOf(it) to floatArrayOf(-it) }
        var qteCalls = 0
        val f1 = Resident.mossTextFeature("qte|v1|1,2,3", "moss") { qteCalls++; Features(floatArrayOf(7f), 3) }
        Resident.park(h); Resident.finish(true)

        // Different prompt & resolution still reuse time modulations and matching token feature.
        begin(job.copy(prompt = "海洋", w = 768, h = 768))
        val m2 = Resident.mossModulations(500f) { modCalls++; floatArrayOf(it) to floatArrayOf(-it) }
        val f2 = Resident.mossTextFeature("qte|v1|1,2,3", "moss") { qteCalls++; Features(floatArrayOf(9f), 3) }
        assertSame(m1.first, m2.first); assertEquals(1, modCalls)
        assertSame(f1.data, f2.data); assertEquals(1, qteCalls)
        Resident.park(take()); Resident.finish(true)

        // Prewarm must never evict parked engine even if auxiliary DSP fails.
        Resident.withoutEvict {
            assertFalse(Resident.makeRoom())
        }
        assertEquals(0, h.closes)
        Resident.putMossPrewarm(host, ResidentOptions(true, true, 10), "qte|v1|4,5", Features(floatArrayOf(11f), 2))
        assertTrue(Resident.hasMossTextFeature("qte|v1|4,5"))
        Resident.mossModeChanged()
        // Wait for queued mossModeChanged task on next worker round.
    }
    @Test fun expiryAndAlwaysRespectLastRun() = worker {
        begin(); val old = take() as Handle; Resident.park(old); Resident.finish(true)
        org.robolectric.shadows.ShadowSystemClock.advanceBy(java.time.Duration.ofMillis(600001L))
        begin(); assertEquals(1, old.closes); Resident.finish(false)
        host.prefs.edit().putInt(ResidentOptions.MINUTES, 0).apply()
        begin(); val held = take() as Handle; Resident.park(held); Resident.finish(true)
        org.robolectric.shadows.ShadowSystemClock.advanceBy(java.time.Duration.ofMillis(3600001L))
        begin(); assertSame(held, take()); Resident.park(held); Resident.finish(false)
    }
}
