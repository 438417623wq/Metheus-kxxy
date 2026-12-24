package dev.kroma.open

import org.json.JSONArray
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.util.Base64
import kotlin.concurrent.thread

/** Exercises the real HTTP/SSE parsing against a tiny local stub server. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class ChatNetTest {
    private lateinit var server: ServerSocket
    private var port = 0
    @Volatile private var lastAuth = ""
    @Volatile private var lastBody = ""
    @Volatile private var lastKey = ""
    @Volatile private var lastExtra = ""
    @Volatile private var mode = "openai"

    @Before fun start() {
        server = ServerSocket(0, 50, InetAddress.getByName("127.0.0.1"))
        port = server.localPort
        thread(isDaemon = true) {
            while (!server.isClosed) {
                val c = runCatching { server.accept() }.getOrNull() ?: break
                thread(isDaemon = true) { runCatching { handle(c) } }
            }
        }
    }
    @After fun stop() { runCatching { server.close() } }

    private fun handle(c: Socket) {
        c.use { s ->
        s.soTimeout = 10000
        val inp = s.getInputStream(); val out = s.getOutputStream()
        fun readLine(): String? {
            val b = StringBuilder()
            while (true) {
                val ch = inp.read(); if (ch < 0) return if (b.isEmpty()) null else b.toString()
                if (ch == '\n'.code) return b.toString().trimEnd('\r')
                b.append(ch.toChar())
            }
        }
        val requestLine = readLine() ?: return
        val path = requestLine.split(" ").getOrNull(1).orEmpty()
        var len = 0
        while (true) {
            val h = readLine() ?: break; if (h.isEmpty()) break
            val k = h.indexOf(':'); if (k <= 0) continue
            val name = h.substring(0, k).trim(); val v = h.substring(k + 1).trim()
            if (name.equals("x-goog-api-key", true) || name.equals("x-api-key", true)) lastKey = v
            if (name.equals("X-Extra", true)) lastExtra = v
            if (name.equals("Authorization", true)) lastAuth = v
            if (name.equals("Content-Length", true)) len = v.toIntOrNull() ?: 0
        }
        val body = ByteArray(len); var got = 0
        while (got < len) { val r = inp.read(body, got, len - got); if (r < 0) break; got += r }
        lastBody = body.toString(Charsets.UTF_8)
        fun respond(code: Int, type: String, bytes: ByteArray) {
            out.write("HTTP/1.1 $code X\r\nContent-Type: $type\r\nContent-Length: ${bytes.size}\r\nConnection: close\r\n\r\n".toByteArray())
            out.write(bytes); out.flush()
        }
        fun json(data: String) = respond(200, "application/json", data.toByteArray())
        when {
            path == "/v1/models" && mode == "denied" -> respond(401, "application/json", "sk-test".toByteArray())
            path == "/v1/models" && mode == "claude" -> json("""{"data":[{"id":"a","display_name":"Claude A"}],"has_more":true,"last_id":"a"}""")
            path == "/v1/models?after_id=a" -> json("""{"data":[{"id":"b"}],"has_more":false}""")
            path == "/v1beta/models" -> json("""{"models":[{"name":"models/a","displayName":"Gem A","supportedGenerationMethods":["generateContent"]},{"name":"models/embed","supportedGenerationMethods":["embedContent"]}],"nextPageToken":"a+b"}""")
            path == "/v1beta/models?pageToken=a%2Bb" -> json("""{"models":[{"name":"models/b"}]}""")
            path == "/v1/models" -> json("""{"data":[{"id":"z"},{"id":"a"},{"id":"z"},{"id":null}]}""")
            path.endsWith("/chat/completions") && mode == "error" -> respond(401, "application/json",
                "{\"error\":{\"message\":\"bad key or quota\"}}".toByteArray())
            path.endsWith("/chat/completions") -> {
                val sse = buildString {
                    append("data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"先想一想\"}}]}\n\n")
                    append("data: {\"choices\":[{\"delta\":{\"content\":\"你好\"}}]}\n\n")
                    append("data: {\"choices\":[{\"delta\":{\"content\":\"，世界<pic>一只橘猫</pic>\"}}]}\n\n")
                    append("data: [DONE]\n\n")
                }
                out.write("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n".toByteArray())
                out.write(sse.toByteArray(Charsets.UTF_8)); out.flush()
            }
            path.endsWith("/images/generations") -> {
                val png = Base64.getDecoder().decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")
                val json = JSONObject().put("data", JSONArray().put(JSONObject().put("b64_json", Base64.getEncoder().encodeToString(png)))).toString()
                respond(200, "application/json", json.toByteArray())
            }
            else -> respond(404, "application/json", "{}".toByteArray())
        }
        }
    }

    private fun conn(kind: String = ConnKind.OPENAI) = Connection(kind = kind, name = "stub",
        baseUrl = "http://127.0.0.1:$port", apiKey = "sk-test", model = "stub-model")

    @Test fun listModelsForChatAndImageWithoutGeneration() {
        for (kind in listOf(ConnKind.OPENAI, ConnKind.IMAGE)) {
            val c = conn(kind).copy(headers = """{"X-Extra":"custom"}""", model = "")
            val models = ChatCatalog.fetch(c.copy(baseUrl = c.baseUrl + "/v1/"), ChatCall())
            assertEquals(listOf("a", "z"), models.map { it.id })
            assertEquals("Bearer sk-test", lastAuth); assertEquals("custom", lastExtra); assertEquals("", lastBody)
        }
    }
    @Test fun geminiDiscoveryFiltersAndFollowsEncodedToken() {
        val models = ChatCatalog.fetch(conn(ConnKind.GEMINI), ChatCall())
        assertEquals(listOf("a", "b"), models.map { it.id })
        assertTrue(models[0].matches("gEm")); assertEquals("sk-test", lastKey)
    }
    @Test fun claudeDiscoveryFollowsCursor() {
        mode = "claude"
        val models = ChatCatalog.fetch(conn(ConnKind.CLAUDE), ChatCall())
        assertEquals(listOf("a", "b"), models.map { it.id })
        assertEquals("Claude A", models[0].title); assertEquals("sk-test", lastKey)
    }
    @Test fun discoveryErrorsHideCredentialsAndRespectStop() {
        mode = "denied"
        val e = assertThrows(ChatHttpException::class.java) { ChatCatalog.fetch(conn(), ChatCall()) }
        assertFalse(ChatCatalog.failure(e).contains("sk-test")); assertTrue(ChatCatalog.failure(e).contains("鉴权"))
        assertThrows(ChatCancelled::class.java) { ChatCatalog.fetch(conn(), ChatCall().apply { cancel() }) }
    }

    @Test fun openAiStreamSplitsReasoningContentAndDone() {
        val deltas = ArrayList<Pair<String, String>>()
        val text = ChatApi.stream(conn(), "系统提示", emptyList(), "你好", 0.3, 128, ChatCall()) { th, tx -> deltas.add(th to tx) }
        assertEquals("你好，世界<pic>一只橘猫</pic>", text)
        assertEquals("先想一想", deltas.filter { it.first.isNotEmpty() }.joinToString("") { it.first })
        assertEquals("你好，世界<pic>一只橘猫</pic>", deltas.filter { it.second.isNotEmpty() }.joinToString("") { it.second })
        assertEquals("Bearer sk-test", lastAuth)
        val body = JSONObject(lastBody)
        assertEquals("stub-model", body.getString("model")); assertTrue(body.getBoolean("stream"))
        assertEquals("系统提示", body.getJSONArray("messages").getJSONObject(0).getString("content"))
        assertEquals(listOf("一只橘猫"), ChatMarkdown.extractPics(text))
    }

    @Test fun httpErrorsCarryTheServerMessage() {
        mode = "error"
        val e = runCatching { ChatApi.stream(conn(), "", emptyList(), "hi", 0.3, 32, ChatCall()) { _, _ -> } }.exceptionOrNull()
        assertTrue(e is ChatHttpException)
        assertTrue(e!!.message!!.contains("401"))
        assertTrue(e.message, e.message!!.contains("bad key or quota"))
    }

    @Test fun cloudImageDecodesBase64IntoPictureCache() {
        val dir = File(System.getProperty("java.io.tmpdir"), "kxxy-img-test-" + System.nanoTime())
        val result = ChatCloudImage.generate(conn(ConnKind.IMAGE), "一只猫", 1024, 1024, null, ChatCall(), dir)
        assertTrue(result.file.isFile)
        assertArrayEquals(Base64.getDecoder().decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="), result.file.readBytes())
        assertEquals(1, result.w); assertEquals(1, result.h)
        assertEquals("一只猫", JSONObject(lastBody).getString("prompt"))
        assertEquals("1024x1024", JSONObject(lastBody).getString("size"))
        dir.deleteRecursively()
    }

    @Test fun cancelledCallStopsBeforeReading() {
        val call = ChatCall(); call.cancel()
        val e = runCatching { ChatApi.stream(conn(), "", emptyList(), "hi", 0.3, 32, call) { _, _ -> } }.exceptionOrNull()
        assertTrue(e is ChatCancelled)
    }
}
