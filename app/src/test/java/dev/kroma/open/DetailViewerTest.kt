package dev.kroma.open

import android.content.ClipboardManager
import android.graphics.Bitmap
import android.os.SystemClock
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.widget.Switch
import android.widget.TextView
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowDialog

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], qualifiers = "zh-rCN-w384dp-h834dp-mdpi")
class DetailViewerTest {
    private lateinit var host: MainActivity
    private val prompt = "光影，肖像，窗边。".repeat(150)
    private val meta = JSONObject().put("prompt", prompt).put("model_id", "moss").put("seed", 36193687189079L)
        .put("model", "MOSS-Image SFT + HaDeS Turbo (for Hexagon v81 NPU, fp16)")
        .put("width", 512).put("height", 512).put("steps", 4).put("sampler", "euler").put("distill_pair", "turbo4")
        .put("source", "tavern").put("fixed_prompt", "固定文字").put("negative", "模糊").put("prompt_original", "原始文字")
        .put("gen", JSONObject().put("seconds", 19.1).put("tokens", 107).put("encode_ms", 1200).put("refiner_ms", 200)
            .put("dit_ms", 15500).put("vae_ms", 2200)).toString()

    @Before fun setup() {
        host = Robolectric.buildActivity(MainActivity::class.java).get()
        Lang.load(host); Lang.set(host, "zh")
    }
    private fun View.all(): Sequence<View> = sequence {
        yield(this@all)
        if (this@all is ViewGroup) for (i in 0 until childCount) yieldAll(getChildAt(i).all())
    }
    private fun View.size(w: Int, h: Int) {
        measure(View.MeasureSpec.makeMeasureSpec(w, View.MeasureSpec.EXACTLY), View.MeasureSpec.makeMeasureSpec(h, View.MeasureSpec.EXACTLY))
        layout(0, 0, w, h)
    }
    private fun bitmap(w: Int = 512, h: Int = w) = Bitmap.createBitmap(w,h,Bitmap.Config.ARGB_8888)

    @Test fun switchIsIndependentOfUpscalingAndRespectsMaster() {
        assertFalse(host.showPictureDetails())
        val panel = host.kxxySettings(View(host)) {}
        val switches = panel.all().filterIsInstance<Switch>().toList()
        val master = switches.first()
        val detail = switches.single { it.text == "详细信息显示" }
        master.performClick(); detail.performClick()
        assertTrue(host.showPictureDetails()); assertFalse(host.kxxy().fixed)
        master.performClick(); assertFalse(host.showPictureDetails())
        master.performClick(); assertTrue(host.showPictureDetails())
        detail.performClick(); assertFalse(host.showPictureDetails())
    }

    @Test fun completeDetailsIncludeFullNamesAndRecordedValues() {
        val loras = JSONArray()
        repeat(8) { loras.put(JSONObject().put("name", "long_name_".repeat(5) + it).put("pct", 75)) }
        val m = JSONObject(meta).put("loras", loras)
        val details = pictureDetails(m.toString())
        assertEquals(prompt, details.prompt)
        for (item in listOf("long_name_".repeat(5) + "7 0.75", "512×512", "36193687189079", "euler", "turbo4", "酒馆生成", "107 tokens", "Refiner 0.2s", "DiT 15.5s", "VAE 2.2s", "19.1s", "固定文字", "原始文字", "模糊", prompt))
            assertTrue(item.take(40), details.text.contains(item))
        assertEquals("turbo4", pictureSampler(m))
        assertEquals("euler", pictureSampler(m.put("distill_pair", "unknown")))
    }

    @Test fun oldAndInvalidPicturesDoNotInventValues() {
        val old = pictureDetails(JSONObject().put("seed", 99).put("prompt", "旧图").toString())
        assertEquals("旧图", old.prompt); assertFalse(old.text.contains("DiT")); assertFalse(old.text.contains("来源"))
        for (missing in listOf(null, "", "bad json", "{}")) assertEquals(tr(R.string.no_information_for_this_picture), pictureDetails(missing).text.toString())
    }

    @Test fun originalAndUpscaledMetadataStaySeparate() {
        val up = enlargedMeta(meta, 1024, 1024, 1300)!!
        assertFalse(JSONObject(meta).has("upscale")); assertEquals(512, JSONObject(up).getInt("width"))
        assertTrue(pictureDetails(up).text.contains("×2  1024×1024 · 1.3s"))
        val twice = enlargedMeta(up,2048,2048,1700)
        assertTrue(pictureDetails(twice).text.contains("×4  2048×2048 · 3.0s"))
        assertNull(enlargedMeta(null,1024,1024,800))
    }

    @Test fun dragScrollCopySwitchImagesAndFold() {
        val zoom = ZoomView(host) {}
        val viewer = DetailViewer(host,zoom)
        val image = bitmap(); zoom.show(image); viewer.bind(image,meta,"1 / 2"); viewer.size(384,704)
        val scroll = viewer.all().filterIsInstance<DetailScroll>().single()
        assertEquals(384,zoom.height); assertEquals(384,scroll.top); assertEquals(320,scroll.height)
        assertTrue(scroll.canScrollVertically(1))
        fun touch(action: Int, y: Float) {
            val t = SystemClock.uptimeMillis()
            val event = MotionEvent.obtain(t,t,action,375f,y,0)
            assertTrue(scroll.dispatchTouchEvent(event));event.recycle()
        }
        touch(MotionEvent.ACTION_DOWN,12f); touch(MotionEvent.ACTION_MOVE,190f); touch(MotionEvent.ACTION_UP,319f)
        assertTrue(scroll.scrollY > 0); assertFalse(scroll.canScrollVertically(1)); assertEquals(0,zoom.top)
        viewer.copy.performClick()
        assertEquals(prompt,host.getSystemService(ClipboardManager::class.java).primaryClip!!.getItemAt(0).text.toString())
        zoom.onTap!!.invoke(); viewer.size(384,704); assertEquals(704,zoom.height)
        zoom.onTap!!.invoke(); viewer.size(384,704); assertEquals(384,zoom.height)
        val portrait = bitmap(300,900); zoom.show(portrait); viewer.bind(portrait,null,"2 / 2"); viewer.size(384,704)
        assertEquals(0,scroll.scrollY); assertTrue(scroll.height >= 260); assertFalse(viewer.copy.isEnabled)
        assertTrue(viewer.all().filterIsInstance<TextView>().any { it.text == "2 / 2" })
    }

    @Test fun resultDialogKeepsButtonsVisibleAndUsesLegacyLayoutWhenOff() {
        host.lastBitmap = bitmap(); host.lastMeta = meta
        for (enabled in listOf(false,true)) {
            host.prefs.edit().putBoolean(Kxxy.ENABLED,true).putBoolean(Kxxy.DETAILS,enabled).apply()
            host.openViewer()
            val dialog = ShadowDialog.getLatestDialog()
            val root = dialog.findViewById<ViewGroup>(android.R.id.content)
            for ((w,h) in listOf(320 to 650,384 to 834,760 to 340)) {
                root.size(w,h)
                assertEquals(enabled,root.all().any { it is DetailViewer })
                val close = root.all().filterIsInstance<TextView>().single { it.text == tr(R.string.close) }
                assertTrue(close.height > 0 && close.width > 0)
                if (enabled) {
                    val scroll = root.all().filterIsInstance<DetailScroll>().single()
                    assertTrue(scroll.height > 0 && scroll.canScrollVertically(1))
                }
            }
            dialog.dismiss()
        }
    }
    @Test fun albumReadsSavedPngWithScrollablePrompt() {
        host.prefs.edit().putBoolean(Kxxy.ENABLED,true).putBoolean(Kxxy.DETAILS,true).apply()
        KromaTree.setAsked(host)
        val file = host.keep(bitmap(128), "album-test", meta)
        assertEquals(meta, PngMeta.read(file.readBytes()))
        file.copyTo(Pictures.albumTarget(host, file.name))
        host.openAlbum()
        val album = ShadowDialog.getLatestDialog()
        val grid = album.findViewById<ViewGroup>(android.R.id.content).all().filterIsInstance<android.widget.GridLayout>().single()
        assertTrue(grid.getChildAt(0).performClick())
        val dialog = ShadowDialog.getLatestDialog()
        assertNotSame(album, dialog)
        val root = dialog.findViewById<ViewGroup>(android.R.id.content)
        val viewer = root.all().filterIsInstance<DetailViewer>().single()
        val deadline = System.nanoTime() + 3_000_000_000L
        while (!viewer.copy.isEnabled && System.nanoTime() < deadline) {
            Thread.sleep(10)
            org.robolectric.Shadows.shadowOf(android.os.Looper.getMainLooper()).idle()
        }
        root.size(384,834)
        assertTrue(viewer.copy.isEnabled)
        assertTrue(viewer.all().filterIsInstance<TextView>().any { it.text.contains(prompt) })
        assertTrue(viewer.all().filterIsInstance<DetailScroll>().single().canScrollVertically(1))
        dialog.dismiss(); album.dismiss()
    }

    @Test fun timingSnapshotsDoNotLeakBetweenPictures() {
        SystemClock.sleep(10)
        val power = org.robolectric.Shadows.shadowOf(host.applicationContext.getSystemService(android.os.PowerManager::class.java))
        power.setCurrentThermalStatus(0)
        GenStats.start(host, moss = true)
        val start = GenStats.now()
        GenStats.record("encode",start,107,start+1800)
        GenStats.record("dit",start,end=start+2500)
        power.setCurrentThermalStatus(2)
        val first = GenStats.take(host)!!
        assertEquals(0, first.getInt("thermal_start"))
        assertEquals(2, first.getInt("thermal_end"))
        GenStats.start(host, moss = true)
        GenStats.stop()
        assertNull(GenStats.take(host))
        GenStats.start(host)
        GenStats.record("vae",start,end=start+360)
        val next = GenStats.take(host)!!
        assertFalse(next.has("thermal_start") || next.has("thermal_end") || next.has("available_start_mb"))
        assertEquals(107, first.getInt("tokens")); assertEquals(1800L,first.getLong("encode_ms"))
        assertEquals(360L,next.getLong("vae_ms")); assertFalse(next.has("tokens")); assertFalse(first.has("vae_ms"))
        assertNull(GenStats.take(host))
    }
}
