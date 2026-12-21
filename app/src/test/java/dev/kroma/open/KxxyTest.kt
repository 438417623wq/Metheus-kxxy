package dev.kroma.open

import org.junit.Assert.*
import org.junit.Test

class KxxyTest {
    private val fixed = Kxxy(enabled = true, fixed = true, keepOriginal = false)
    private val saved = mutableListOf<String>()
    private var failures = 0
    private var stopped = false

    private fun picture(options: Kxxy = fixed, src: String = "image", enlarge: (String) -> String = { "$it-2x" }) =
        options.finish(src, options.automatic(false, false) { true }, { stopped }, enlarge,
            save = { image, enlarged ->
                assertEquals(enlarged, image.endsWith("-2x"))
                saved.add(image)
                saved.size
            }, onFailure = { failures++ })

    @Test fun requiresBothSwitchesAndModel() {
        picture(fixed.copy(enabled = false)) { error("master off") }
        picture(fixed.copy(fixed = false)) { error("fixed off") }
        assertEquals(listOf("image", "image"), saved)
        assertEquals(0, failures)
        assertFalse(fixed.automatic(false, false) { false })
        assertFalse(fixed.automatic(true, false) { true })
        assertFalse(fixed.automatic(false, true) { true })
    }

    @Test fun batchEnlargesEachPictureJustOnce() {
        repeat(14) { picture(src = "p$it") }
        assertEquals((0..13).map { "p$it-2x" }, saved)
    }

    @Test fun optionalSourceBeforeFinalPicture() {
        assertEquals("image-2x" to 2, picture(fixed.copy(keepOriginal = true)))
        assertEquals(listOf("image", "image-2x"), saved)
    }

    @Test fun failuresKeepExactlyOneOriginalAndNextImageStillWorks() {
        picture { error("DSP unavailable") }
        picture(fixed.copy(keepOriginal = true)) { throw OutOfMemoryError("low memory") }
        picture()
        assertEquals(2, failures)
        assertEquals(listOf("image", "image", "image-2x"), saved)
    }

    @Test fun stoppingBeforeOrDuringUpscalePreservesSource() {
        picture { throw InterruptedException() }
        picture { stopped = true; "image-2x" }
        picture { error("already stopped") }
        assertEquals(0, failures)
        assertEquals(listOf("image", "image", "image"), saved)
    }

    @Test fun failedOutputWriteFallsBackToOriginal() {
        val result = fixed.finish("image", true, { false }, { "image-2x" },
            save = { image, enlarged -> if (enlarged) throw java.io.IOException() else image },
            onFailure = { failures++ })
        assertEquals(1, failures)
        assertEquals("image" to "image", result)
    }
}
