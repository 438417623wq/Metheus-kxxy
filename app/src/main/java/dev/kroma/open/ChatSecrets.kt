package dev.kroma.open

import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/** New credentials use Android Keystore. Older entries remain readable until re-saved. */
internal object ChatSecrets {
    private const val ALIAS = "kxxy_chat_key"
    private const val PREFIX = "k1:"
    private const val FALLBACK = "p1:"
    @Volatile private var cached: SecretKey? = null

    private fun key(): SecretKey? {
        cached?.let { return it }
        return try {
            val ks = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
            (ks.getKey(ALIAS, null) as? SecretKey)?.let { cached = it; return it }
            val gen = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
            gen.init(KeyGenParameterSpec.Builder(ALIAS, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setKeySize(256).build())
            gen.generateKey().also { cached = it }
        } catch (_: Throwable) { null }
    }

    fun encrypt(plain: String, secret: SecretKey? = null): String {
        if (plain.isEmpty()) return ""
        val k = secret ?: checkNotNull(key()) { "系统密钥库不可用" }
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.ENCRYPT_MODE, k)
        val out = cipher.iv + cipher.doFinal(plain.toByteArray(Charsets.UTF_8))
        return PREFIX + Base64.encodeToString(out, Base64.NO_WRAP)
    }

    fun decrypt(enc: String, secret: SecretKey? = null): String {
        if (enc.isEmpty()) return ""
        if (enc.startsWith(FALLBACK)) return runCatching {
            String(xor(Base64.decode(enc.removePrefix(FALLBACK), Base64.NO_WRAP)), Charsets.UTF_8)
        }.getOrDefault("")
        if (!enc.startsWith(PREFIX)) return enc
        val k = secret ?: key() ?: return ""
        return runCatching {
            val raw = Base64.decode(enc.removePrefix(PREFIX), Base64.NO_WRAP)
            val cipher = Cipher.getInstance("AES/GCM/NoPadding")
            cipher.init(Cipher.DECRYPT_MODE, k, GCMParameterSpec(128, raw, 0, 12))
            String(cipher.doFinal(raw, 12, raw.size - 12), Charsets.UTF_8)
        }.getOrDefault("")
    }

    private fun xor(bytes: ByteArray): ByteArray {
        val mask = "kxxy-chat-key-v1".toByteArray(Charsets.UTF_8)
        return ByteArray(bytes.size) { (bytes[it].toInt() xor mask[it % mask.size].toInt()).toByte() }
    }
}
