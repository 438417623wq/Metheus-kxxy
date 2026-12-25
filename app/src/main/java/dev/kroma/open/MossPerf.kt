package dev.kroma.open

import android.content.Context
import java.io.File

/** Only explicit -PmossBench=true builds write this local, size-bounded numeric log.
 * No free text, prompts, tokens, model names, paths, seeds or images are accepted. */
internal object MossPerf {
    enum class Event(val fields: Int) {
        START(8), CONFIG(6), TEXT(2), REFINE(2), CORE(8), ENCODE(16), STEP(40), BACKBONE(1), DIT(1), DONE(4), ERROR(1)
    }
    private var file: File? = null
    private const val LIMIT = 64 * 1024L

    @Synchronized fun init(ctx: Context) {
        if (!BuildConfig.MOSS_BENCH) return
        file = runCatching { ctx.externalCacheDir?.resolve("moss-perf-v3.csv") }.getOrNull()
    }

    @Synchronized fun record(event: Event, vararg data: Long) {
        if (!BuildConfig.MOSS_BENCH) return
        val dest = file ?: return
        runCatching {
            val row = row(event, GenStats.now(), data)
            // Leave space for the full four-step trial when rotating.
            if (rotate(dest.length(), event, row.length)) dest.writeText(row) else dest.appendText(row)
        }
    }

    internal fun rotate(size: Long, event: Event, bytes: Int) =
        size + bytes > LIMIT || (event == Event.START && size + 8192 > LIMIT)

    internal fun row(event: Event, time: Long, data: LongArray): String {
        require(data.size == event.fields)
        return event.name + "," + time + "," + data.joinToString(",") + "\n"
    }
}
