package dev.kroma.open

import android.util.Half
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Model tensors store little-endian IEEE binary16 bit patterns. */
internal fun modelFp16(bytes: ByteArray): FloatArray {
    val words = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
    // Lint 31.6 interprets Half.toFloat's Float return as a widening of its
    // Short argument. The call below explicitly decodes the half-precision bits.
    @android.annotation.SuppressLint("HalfFloat")
    val values = FloatArray(words.limit()) { Half.toFloat(words.get(it)) }
    return values
}
