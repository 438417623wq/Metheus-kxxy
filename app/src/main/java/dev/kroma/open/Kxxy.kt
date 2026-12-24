package dev.kroma.open

/** Take one snapshot per picture. The original is saved at most once, even if the upscaler fails. */
internal data class Kxxy(val enabled: Boolean, val fixed: Boolean, val keepOriginal: Boolean) {
    companion object {
        const val DETAILS = "kxxy_picture_details"
        const val CHAT = "kxxy_chat"
        const val FOLDED = "kxxy_folded"
        const val ENABLED = "kxxy_enabled"
        const val MOSS_FAST = "kxxy_moss_fast"
        const val MOSS_NATIVE = "kxxy_moss_native"
        const val MOSS_CORE = "kxxy_moss_core"
        const val MOSS_V81 = "kxxy_moss_v81"
        const val MOSS_V81_FAST = "kxxy_moss_v81_fast"
        const val MOSS_V81_VAE = "kxxy_moss_v81_vae"
        const val MOSS_V81_CACHE = "kxxy_moss_v81_cache"
        const val MOSS_ECO_POWER = "kxxy_moss_eco_power"
        const val MOSS_AUTO_BAKE = "kxxy_moss_auto_bake"
        const val MOSS_INT8 = "kxxy_moss_int8"
        const val MOSS_W4A8 = "kxxy_moss_w4a8"
        const val MOSS_FULL_RES = "kxxy_moss_full_res"
        const val MOSS_TEACACHE = "kxxy_moss_teacache"
        const val MOSS_COARSE_STEP = "kxxy_moss_coarse_step"
        const val MOSS_PREENCODE = "kxxy_moss_preencode"
        const val MOSS_QTE = "kxxy_moss_qte"
        const val MOSS_QTE_Q4 = "kxxy_moss_qte_q4"
        const val MOSS_QTE_W5A8 = "kxxy_moss_qte_w5a8"
        const val MOSS_QTE_PREFIX = "kxxy_moss_qte_prefix"
        const val MOSS_QTE_BATCH = "kxxy_moss_qte_batch"
        const val MOSS_QTE_REFINE = "kxxy_moss_qte_refine"
        const val MOSS_QTE_REFINE_CACHE = "kxxy_moss_qte_refine_cache"
        const val MOSS_PIPELINE = "kxxy_moss_pipeline"
        const val MOSS_PARTIAL_UNMAP = "kxxy_moss_partial_unmap"
        const val MOSS_TURBO_UI = "kxxy_moss_turbo_ui"
        fun mossFast(prefs: android.content.SharedPreferences) =
            prefs.getBoolean(ENABLED, false) && prefs.getBoolean(MOSS_FAST, true)
        fun mossPreencode(prefs: android.content.SharedPreferences) =
            prefs.getBoolean(ENABLED, false) && prefs.getBoolean(ResidentOptions.ON, false) &&
                prefs.getBoolean(ResidentOptions.CACHE, true) && prefs.getBoolean(MOSS_PREENCODE, false)
        fun mossQte(prefs: android.content.SharedPreferences) =
            prefs.getBoolean(ENABLED, false) && prefs.getBoolean(MOSS_QTE, true)
        fun mossQteQ4(prefs: android.content.SharedPreferences) =
            prefs.getBoolean(ENABLED, false) && prefs.getBoolean(MOSS_QTE_Q4, false)
        fun mossQteW5A8(prefs: android.content.SharedPreferences) =
            prefs.getBoolean(ENABLED, false) && prefs.getBoolean(MOSS_QTE, true) && prefs.getBoolean(MOSS_QTE_W5A8, false)
        fun mossQtePrefix(prefs: android.content.SharedPreferences) =
            mossQte(prefs) && prefs.getBoolean(MOSS_QTE_PREFIX, true)
        fun mossQteBatch(prefs: android.content.SharedPreferences) =
            mossQte(prefs) && prefs.getBoolean(MOSS_QTE_BATCH, true)
        fun mossQteRefine(prefs: android.content.SharedPreferences) =
            mossQte(prefs) && prefs.getBoolean(MOSS_QTE_REFINE, true)
        fun mossQteRefineCache(prefs: android.content.SharedPreferences) =
            mossQteRefine(prefs) && prefs.getBoolean(MOSS_QTE_REFINE_CACHE, true)
        fun mossV81Fast(prefs: android.content.SharedPreferences) =
            prefs.getBoolean(ENABLED, false) && prefs.getBoolean(MOSS_V81, false) && prefs.getBoolean(MOSS_V81_FAST, true)
        fun mossV81Vae(prefs: android.content.SharedPreferences) =
            prefs.getBoolean(ENABLED, false) && prefs.getBoolean(MOSS_V81, false) && prefs.getBoolean(MOSS_V81_VAE, true)
        fun mossV81Cache(prefs: android.content.SharedPreferences) =
            prefs.getBoolean(ENABLED, false) && prefs.getBoolean(MOSS_V81, false) && prefs.getBoolean(MOSS_V81_CACHE, true)
        fun mossAutoBake(prefs: android.content.SharedPreferences) =
            prefs.getBoolean(ENABLED, false) && prefs.getBoolean(MOSS_AUTO_BAKE, false)
        fun mossInt8(prefs: android.content.SharedPreferences) =
            prefs.getBoolean(ENABLED, false) && prefs.getBoolean(MOSS_INT8, false)
        fun mossW4a8(prefs: android.content.SharedPreferences) =
            prefs.getBoolean(ENABLED, false) && prefs.getBoolean(MOSS_W4A8, false)
        fun mossFullRes(prefs: android.content.SharedPreferences) =
            prefs.getBoolean(ENABLED, false) && prefs.getBoolean(MOSS_FULL_RES, true)
        fun mossTeaCache(prefs: android.content.SharedPreferences) =
            prefs.getBoolean(ENABLED, false) && prefs.getBoolean(MOSS_TEACACHE, false)
        fun mossCoarseStep(prefs: android.content.SharedPreferences) =
            prefs.getBoolean(ENABLED, false) && prefs.getBoolean(MOSS_COARSE_STEP, false)
        fun mossPipeline(prefs: android.content.SharedPreferences) =
            prefs.getBoolean(ENABLED, false) && prefs.getBoolean(MOSS_PIPELINE, true)
        fun mossPartialUnmap(prefs: android.content.SharedPreferences) =
            prefs.getBoolean(ENABLED, false) && prefs.getBoolean(MOSS_PARTIAL_UNMAP, true)
        fun mossTurboUi(prefs: android.content.SharedPreferences) =
            prefs.getBoolean(ENABLED, false) && prefs.getBoolean(MOSS_TURBO_UI, false)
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
