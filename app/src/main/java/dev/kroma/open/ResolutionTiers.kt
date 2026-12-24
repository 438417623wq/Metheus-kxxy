package dev.kroma.open

/** The three home-screen resolution shortcuts, ordered by the seven aspect-ratio chips. */
internal object ResolutionTiers {
    internal data class Tier(val key: String, val sizes: List<Pair<Int, Int>>)

    val all = listOf(
        Tier("512", listOf(
            512 to 512, 384 to 576, 576 to 384, 384 to 512, 512 to 384, 384 to 704, 704 to 384
        )),
        Tier("704", listOf(
            704 to 704, 512 to 768, 768 to 512, 576 to 768, 768 to 576, 512 to 896, 896 to 512
        )),
        Tier("768", listOf(
            768 to 768, 640 to 960, 960 to 640, 640 to 832, 832 to 640, 576 to 1024, 1024 to 576
        )),
    )

    fun size(key: String, ratioIndex: Int): Pair<Int, Int>? =
        all.firstOrNull { it.key == key }?.sizes?.getOrNull(ratioIndex)

    fun matchingKey(ratioIndex: Int, width: Int, height: Int): String? =
        all.firstOrNull { it.sizes.getOrNull(ratioIndex) == (width to height) }?.key
}
