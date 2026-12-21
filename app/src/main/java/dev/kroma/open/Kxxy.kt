package dev.kroma.open

/** Take one snapshot per picture. The original is saved at most once, even if the upscaler fails. */
internal data class Kxxy(val enabled: Boolean, val fixed: Boolean, val keepOriginal: Boolean) {
    companion object {
        const val DETAILS = "kxxy_picture_details"
        const val FOLDED = "kxxy_folded"
        const val ENABLED = "kxxy_enabled"
        const val FIXED = "kxxy_fixed_upscale"
        const val KEEP_ORIGINAL = "kxxy_keep_original"
    }

    fun automatic(external: Boolean, graphUpscale: Boolean, available: () -> Boolean) =
        enabled && fixed && !external && !graphUpscale && available()

    fun <T : Any, F> finish(
        original: T, automatic: Boolean, stopped: () -> Boolean,
        enlarge: (T) -> T, save: (T, Boolean) -> F, onFailure: (Throwable) -> Unit
    ): Pair<T, F> {
        fun saveSource() = original to save(original, false)
        if (!automatic || stopped()) return saveSource()
        val backup = if (keepOriginal) saveSource() else null
        try {
            val result = enlarge(original)
            if (!stopped()) return result to save(result, true)
        } catch (e: InterruptedException) {
            // Stop cancels the remaining tiles and the batch, but the picture is already complete.
        } catch (e: Throwable) {
            if (e !is Exception && e !is OutOfMemoryError && e !is LinkageError) throw e
            if (!stopped()) onFailure(e)
        }
        return backup ?: saveSource()
    }
}

internal fun MainActivity.kxxy() = Kxxy(
    prefs.getBoolean(Kxxy.ENABLED, false), prefs.getBoolean(Kxxy.FIXED, false),
    prefs.getBoolean(Kxxy.KEEP_ORIGINAL, false)
)
