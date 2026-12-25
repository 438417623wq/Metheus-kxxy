package dev.kroma.open

import android.content.SharedPreferences
import android.os.SystemClock
import java.io.File
import java.lang.reflect.Proxy
import java.nio.ByteBuffer
import java.nio.FloatBuffer
import java.security.MessageDigest
import kotlin.system.exitProcess

// Runs with an isolated app_process class path. No writes to the installed app.
internal object StageBench {
    private const val prompt = "A small orange cat asleep in a blue wooden boat on a calm lake, soft morning light, detailed watercolor painting, green trees reflected in the water, distant mountains, a few white clouds in the sky, fine brush strokes and a warm color palette, gentle ripples and floating lilies."
    private var step = 0
    private fun hash(data: ByteBuffer): String = MessageDigest.getInstance("SHA-256")
        .digest(data.array()).joinToString("") { "%02x".format(it) }

    private fun floats(values: FloatArray) = ByteBuffer.allocate(values.size * 4).apply {
        asFloatBuffer().put(values)
    }

    // SHA-256 over big-endian floats, as in the historical latent fixture.
    fun trace(name: String, values: FloatArray) {
        if (name == "input") step++
        val tag = if (step == 0) name else "step=$step $name"
        println("TRACE $tag size=${values.size} sha256=${hash(floats(values))}")
    }

    // Only the live rows are input to the next stage. Do not hash unused tail tiles
    // or change the position, limit or byte order of the buffer passed to JNI.
    fun sequence(name: String, buffer: FloatBuffer, valid: Int) {
        val view = buffer.duplicate()
        view.position(0)
        view.limit(valid * MossGen.D)
        val md = MessageDigest.getInstance("SHA-256")
        val chunk = ByteBuffer.allocate(65536)
        val src = FloatArray(chunk.capacity() / 4)
        while (view.hasRemaining()) {
            val n = minOf(view.remaining(), src.size)
            view.get(src, 0, n)
            chunk.asFloatBuffer().put(src, 0, n)
            md.update(chunk.array(), 0, n * 4)
        }
        val digest = md.digest().joinToString("") { "%02x".format(it) }
        println("TRACE step=$step $name size=${view.limit()} sha256=$digest")
    }

    private fun set(owner: Any, key: String, value: Any) {
        owner.javaClass.getDeclaredField(key).apply { isAccessible = true }.set(null, value)
    }

    private inline fun <reified T> proxy(crossinline call: (Any, String, Array<out Any?>) -> Any?): T =
        Proxy.newProxyInstance(javaClass.classLoader, arrayOf(T::class.java)) { p, m, args ->
            call(p, m.name, args ?: emptyArray())
        } as T

    private fun options(): MossEngineOptions {
        val enabled = setOf("kxxy_enabled", "kxxy_moss_fast", "kxxy_moss_native", "kxxy_moss_core", "kxxy_moss_v81")
        val prefs = proxy<SharedPreferences> { _, _, a -> if (a[0] in enabled) true else a[1] }
        set(Advanced, "p", prefs)
        Advanced.kind = "moss"
        set(Resident, "options", ResidentOptions(true, true, 10))
        set(Resident, "owner", Thread.currentThread())
        set(Resident, "model", "moss")
        set(Resident, "mossEngineRev", "bench")
        val modes = mutableMapOf<String, Int>()
        val editor = proxy<SharedPreferences.Editor> { p, m, a ->
            when (m) {
                "putInt" -> { modes[a[0] as String] = a[1] as Int; p }
                "remove" -> { modes.remove(a[0]); p }
                "apply" -> { println("CACHE write $modes"); null }
                else -> error(m)
            }
        }
        set(MossCore, "cachePrefs", proxy<SharedPreferences> { _, m, a ->
            when (m) {
                "edit" -> editor
                "getInt" -> (modes[a[0]] ?: a[1]).also { println("CACHE read ${a[0]} $it") }
                else -> error(m)
            }
        })
        return MossEngineOptions(prefs, 512, 512).also { check(it.fusion) }
    }

    private fun sample(): String {
        fun read(service: String, key: String): Int {
            val p = ProcessBuilder("/system/bin/dumpsys", service).start()
            val lines = p.inputStream.bufferedReader().use { it.readLines() }
            check(p.waitFor() == 0)
            return lines.first { it.trim().startsWith(key) }.substringAfter(key).trim().toInt()
        }
        val mb = MossCore.availableMb()
        val temp = read("battery", "temperature:")
        val thermal = read("thermalservice", "Thermal Status:")
        check(temp in 1..429 && thermal in 0..2) { "Thermal pause $temp $thermal" }
        return "$temp,$thermal,$mb"
    }

    @JvmStatic fun main(args: Array<String>) {
        check(android.os.Build.MODEL == "25102RKBEC")
        val mode = args.single()
        check(mode in listOf("release", "keep"))
        val drop = mode == "release"
        val pid = android.os.Process.myPid()
        println("COLD pid=$pid case=$mode")
        listOf("kengine", "mosscore", "mossbridge", "mossqte").forEach(System::loadLibrary)
        val opts = options()
        val log = File(checkNotNull(System.getenv("LD_LIBRARY_PATH")), "run-$pid.log")
        check(log.createNewFile()) { "Cannot create unique log $log" }
        set(Logs, "file", log)
        val base = File("/sdcard/Android/data/dev.kroma.open.kxxy/files")
        val engine = File(base, "custom/OneObsession_MOSS_4step_Q4/engine")
        val bundle = File(base, "moss_bundle")
        val ids = MossText.ids(File(bundle, "tok"), prompt)
        check(ids.size == 69)
        val before = sample()
        println("START 0 $mode $before")
        val start = SystemClock.elapsedRealtime()
        var released: Boolean? = null
        val release = Thread {
            val begin = SystemClock.elapsedRealtime()
            released = MossQte.releaseIdleBuffers(if (drop) 1L else 0L)
            println("RELEASE after encode result=$released wait_ms=${SystemClock.elapsedRealtime() - begin}")
        }
        val enc = MossQte.encodeDetailed(File(bundle, "qte_q4"), ids, { msg ->
            println(msg)
            if (msg.startsWith("moss qte: opened")) {
                release.start()
                val deadline = SystemClock.elapsedRealtime() + 1000
                while (release.state != Thread.State.BLOCKED && SystemClock.elapsedRealtime() < deadline) Thread.yield()
                check(release.state == Thread.State.BLOCKED)
            }
        }, 0, false)
        release.join()
        check(released == drop && (!drop || !MossQte.releaseIdleBuffers(1)))
        val hidden = checkNotNull(enc).hidden
        val fixture = File(checkNotNull(System.getenv("LD_LIBRARY_PATH")), "cat-69.bin")
        check(fixture.readBytes().contentEquals(floats(hidden).array())) { "QTE output" }
        println("QTE byte comparison OK")
        val encoded = SystemClock.elapsedRealtime()
        val latent = MossGen(engine, ::println).use { gen ->
            gen.engineOptions = opts
            val sig = Sched.forSampler("uni_pc", 4, 5.0, "normal")
            val result = gen.generateFlow(hidden, ids.size, null, 0, 32, 32, 12345L, sig,
                "uni_pc", 1f, refineKey = "cat-69-engine-0")
            check(gen.decoderEligible && result.all { it.isFinite() })
            result
        }
        val sampled = SystemClock.elapsedRealtime()
        val image = MossGen.decode(latent, 32, 32, File(bundle, "vae"), true)
        val finish = SystemClock.elapsedRealtime()
        val after = sample()
        val lines = log.readLines()
        lines.forEach { println("APP $it") }
        check(lines.any { "vae on v81 DSP:" in it })
        val pixels = ByteBuffer.allocate(image.byteCount)
        image.copyPixelsToBuffer(pixels)
        image.recycle()
        println("RUN 0 model=$mode eligible=true vae_path=v81 encode=${encoded - start} sample=${sampled - encoded}" +
            " vae=${finish - sampled} total=${finish - start} before=$before after=$after" +
            " latent=${hash(floats(latent))} pixels=${hash(pixels)}")
        Resident.makeRoom()
        MossQte.closeSession()
        println("DONE")
        exitProcess(0)
    }
}
