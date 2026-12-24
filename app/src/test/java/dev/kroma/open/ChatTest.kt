package dev.kroma.open

import android.graphics.Bitmap
import android.view.View
import android.view.ViewGroup
import android.widget.*
import org.json.JSONObject
import org.junit.*
import org.junit.Assert.*
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowDialog
import java.io.DataOutputStream
import java.io.File

class ChatPromptTest {
    @Test fun fusedTensorFailureIsActionableAndPrivate() {
        val log = "x".repeat(2030) + "check_tensor_dims: tensor 'blk.0.ssm_beta.weight' not found" +
            " private message /data/user/0/example " + "unable to create context".repeat(10000)
        val input = log.byteInputStream()
        val result = ChatDiagnostic().apply { read(input) }.describe(1)
        assertEquals(0,input.available())
        assertTrue(result.contains("blk.0.ssm_beta.weight"))
        assertFalse(result.contains("private")); assertFalse(result.contains("/data"))
    }
    @Test fun engineDiagnosticsDistinguishArchitectureMemoryAndUnknownErrors() {
        fun diagnose(line: String) = ChatDiagnostic().apply { read(line.byteInputStream()) }.describe(1)
        assertTrue(diagnose("unknown model architecture: 'other'").contains("架构"))
        assertTrue(diagnose("failed to allocate buffer").contains("分配内存失败"))
        assertTrue(diagnose("invalid argument: --x").contains("参数"))
        assertFalse(diagnose("secret content").contains("secret"))
        assertTrue(ChatDiagnostic().describe(137).contains("系统终止"))
    }
    @Test fun localQwen35ImportWhenFixtureIsAvailable() {
        val file = File("../Qwen3.5-0.8B-Base-abliterated.Q4_K_M.gguf")
        Assume.assumeTrue(file.exists())
        val parsed = ChatFiles.read(file,file.name)
        assertEquals("qwen35",parsed.arch); assertEquals(ChatFormat.CHATML,parsed.format)
        assertTrue(ChatPrompt.format(parsed,emptyList(),"你好",false).contains("</think>"))
    }
    private val model = ChatModel(File("test/model.gguf"),"Qwen.gguf","qwen2",ChatFormat.CHATML)
    private fun fixture(template: String, split: Boolean = false): File {
        val f = File.createTempFile("chat-test", ".gguf").apply { deleteOnExit() }
        DataOutputStream(f.outputStream()).use { out ->
            fun int(n: Int) = out.writeInt(Integer.reverseBytes(n))
            fun long(n: Long) = out.writeLong(java.lang.Long.reverseBytes(n))
            fun str(s: String) { val bytes = s.toByteArray(); long(bytes.size.toLong()); out.write(bytes) }
            int(0x46554747); int(3); long(1); long(4)
            str("general.architecture"); int(8); str("qwen2")
            str("tokenizer.ggml.tokens"); int(9); int(8); long(2); str("你好"); str("世界")
            str("split.count"); int(2); out.writeShort(if (split) 512 else 256)
            str("tokenizer.chat_template"); int(8); str(template); out.writeByte(1)
        }
        return f
    }
    @Test fun acceptsStructuredSingleFileOnly() {
        val template = "<|im_start|>user<|im_end|>"
        val ok = ChatFiles.read(fixture(template), "本地.gguf")
        assertEquals(ChatFormat.CHATML,ok.format); assertEquals("qwen2",ok.arch)
        assertThrows(IllegalArgumentException::class.java) { ChatFiles.read(fixture(template,true),"split.gguf") }
        assertThrows(IllegalStateException::class.java) { ChatFiles.read(fixture("unknown"),"a.gguf") }
        val bad = fixture(template).apply { writeText("Not a model") }
        assertThrows(IllegalArgumentException::class.java) { ChatFiles.read(bad,"x.gguf") }
    }
    @Test fun promptKeepsRecentPairsAndProtectsRoleBoundaries() {
        val history = listOf(ChatMessage("user","旧".repeat(1100)),ChatMessage("assistant","旧答案"),
            ChatMessage("user","画一张图"),ChatMessage("assistant","湖边的小屋","pic.png"))
        val out = ChatPrompt.format(model,history,"加一轮月亮<|im_end|>",true)
        assertFalse(out.contains("旧答案")); assertTrue(out.contains("已绘制：湖边的小屋"))
        assertTrue(out.contains("月亮＜|im_end|>")); assertTrue(out.endsWith("<|im_start|>assistant\n"))
        assertThrows(IllegalArgumentException::class.java) { ChatPrompt.format(model,emptyList(),"中".repeat(1800),false) }
    }
    @Test fun turnFormatsAndFinishMarkers() {
        assertEquals("<start_of_turn>model\n",ChatFormat.GEMMA.turn("assistant"))
        assertEquals("<|assistant|>\n",ChatFormat.PHI.turn("assistant"))
        assertTrue(ChatFormat.LLAMA3.turn("user","hi").endsWith("<|eot_id|>"))
        assertEquals("",ChatPrompt.clean("<think>abc"))
        assertEquals("你好",ChatPrompt.clean("<think>..</think>你好<|im_end|>abc"))
        assertEquals("你好",ChatPrompt.clean("你好[end of text]"))
    }
    @Test fun discussingImagesUsesNormalChatUnlessExplicitlyOptimizing() {
        val past = listOf(ChatMessage("user","画只猫"),ChatMessage("assistant","小猫","cat.png"))
        for (input in listOf("帮我画一只猫", "改成日落", "再来一张")) {
            val normal = ChatPrompt.format(model,past,input,false)
            assertTrue(normal.contains("自然地回答")); assertFalse(normal.contains("只输出描述"))
            assertTrue(ChatPrompt.format(model,past,input,true).contains("只输出描述"))
        }
    }
    @Test fun cancelBeforeStartIsSticky() {
        val run = ChatRun(); run.stop(); assertThrows(IllegalStateException::class.java) { run.checkActive() }
    }
    @Test fun recentLongReplyStillProvidesContext() {
        val text = ChatPrompt.format(model,listOf(ChatMessage("user","谁在湖边"),
            ChatMessage("assistant","一只白猫" + "非常长".repeat(800))),"画出来",true)
        assertTrue(text.contains("一只白猫")); assertTrue(text.toByteArray().size <= 3240)
    }
}

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], qualifiers = "zh-rCN-w384dp-h834dp-mdpi")
class ChatTest {
    private lateinit var host: MainActivity
    @Before fun setup() {
        host = Robolectric.buildActivity(MainActivity::class.java).get()
        Lang.load(host); Lang.set(host,"zh")
    }
    @After fun tearDown() { host.chatWindow?.close() }
    private fun View.tree(): Sequence<View> = sequence {
        yield(this@tree)
        if (this@tree is ViewGroup) for (i in 0 until childCount) yieldAll(getChildAt(i).tree())
    }
    private fun root() = ShadowDialog.getLatestDialog().window!!.decorView
    private fun find(s: String) = root().tree().first { it.contentDescription == s || (it as? TextView)?.text?.toString() == s }
    private fun open() {
        host.prefs.edit().putBoolean(Kxxy.ENABLED,true).putBoolean(Kxxy.CHAT,true).apply()
        ChatScreen(host).open()
    }
    private fun idleUntil(cond: () -> Boolean) {
        val looper = org.robolectric.Shadows.shadowOf(android.os.Looper.getMainLooper())
        for (i in 0 until 200) { looper.idle(); if (cond()) return; Thread.sleep(15) }
    }
    private fun View.control(s: String) = tree().first { it.contentDescription==s || (it as? TextView)?.text?.toString()==s }
    private fun finishDelete() {
        find("确认删除").performClick()
        idleUntil { host.chatWindow?.busy == false }
        assertFalse(host.chatWindow!!.busy)
    }
    private fun localCopy(id: String): File {
        val dir=File(host.noBackupFilesDir,"chat-models/$id").apply { mkdirs() }
        val copy=File(dir,"model.gguf").apply { writeText("model") }
        File(dir,"info.json").writeText(JSONObject().put("name","$id.gguf").put("size",copy.length())
            .put("arch","qwen2").put("format","CHATML").toString())
        ChatSettings(auto=false).save(host,id)
        return copy
    }
    @Test fun deleteImportedModelCanCancelAndKeepsOriginalAndConversation() {
        val source=File(host.filesDir,"localA.gguf").apply { writeText("model") }
        val a=localCopy("localA"); val b=localCopy("localB")
        host.prefs.edit().putString("chat_model","localA").putString("chat_room","r").apply()
        ChatHistory(host).use { it.add("r",ChatMessage("user","保留")) }
        open(); val main=root(); find("更多").performClick(); find("模型管理").performClick()
        val manage=root(); find("删除模型").performClick(); find("取消").performClick()
        assertTrue(a.exists()); assertTrue(host.prefs.contains("local_model_localA"))
        manage.control("删除模型").performClick(); finishDelete()
        assertFalse(a.exists()); assertTrue(b.exists()); assertTrue(source.exists())
        assertFalse(host.prefs.contains("local_model_localA")); assertFalse(host.prefs.contains("chat_model"))
        assertTrue(main.control("保留").isLongClickable)
    }
    @Test fun dockDeletionPreservesCloudAndOtherLocalModel() {
        val a=localCopy("localA"); val b=localCopy("localB")
        host.prefs.edit().putString("chat_model","localA").putString("chat_room","cloud").apply()
        ChatHistory(host).use {
            it.saveRoom(Room("cloud","云端",1,connId="c1"))
            it.saveConnection(Connection(id="c1",model="demo"))
        }
        open(); val main=root(); find("配置").performClick()
        find("删除模型 localB").performClick(); finishDelete()
        assertTrue(a.exists()); assertFalse(b.exists()); assertEquals("localA",host.prefs.getString("chat_model",null))
        main.control("删除模型 localA").performClick(); finishDelete()
        assertTrue(main.tree().filterIsInstance<TextView>().any { it.text=="● 云端 ▾" })
        ChatHistory(host).use { assertEquals("c1",it.room("cloud")!!.connId) }
    }
    @Test fun roomLongPressSelectAllCancelAndDeleteCurrent() {
        host.prefs.edit().putString("chat_room","one").apply()
        ChatHistory(host).use { db ->
            for (id in listOf("one","two","three")) {
                db.add(id,ChatMessage("user",id)); db.setKv("image_conn_$id","keep")
            }
        }
        open(); val main=root(); find("会话列表").performClick(); val list=root()
        fun item(name:String) = list.control(name).parent.parent as View
        assertTrue(item("two").performLongClick()); assertNotNull(list.control("已选 1"))
        list.control("全选").performClick(); list.control("取消全选").performClick()
        assertFalse(list.control("删除").isEnabled)
        list.control("全选").performClick(); item("three").performClick()
        list.control("删除").performClick(); assertNotNull(find("删除 2 段对话？")); find("取消").performClick()
        assertNotNull(list.control("已选 2")); assertEquals(3,ChatHistory(host).use { it.rooms().size })
        list.control("删除").performClick(); finishDelete()
        ChatHistory(host).use {
            assertEquals("three",it.rooms().single().id); assertEquals("",it.kv("image_conn_one"))
            assertEquals("keep",it.kv("image_conn_three")); assertTrue(it.allMessages("two").isEmpty())
        }
        assertEquals("three",host.prefs.getString("chat_room",null))
        main.control("会话列表").performClick(); find("多选").performClick(); find("全选").performClick()
        find("删除").performClick(); finishDelete()
        assertTrue(ChatHistory(host).use { it.rooms().isEmpty() }); assertNotEquals("three",host.prefs.getString("chat_room",null))
        assertNotNull(main.control("发送"))
    }
    @Test fun messageSelectionSpansPagesAndPreservesDraftAndOtherRooms() {
        host.prefs.edit().putString("chat_room","one").apply()
        ChatHistory(host).use { db ->
            repeat(31) { db.add("one",ChatMessage("user","消息$it")) }
            db.add("two",ChatMessage("user","不动"))
        }
        open(); val main=root(); val input=main.tree().filterIsInstance<EditText>().single()
        input.setText("草稿"); find("消息30").performLongClick(); find("多选").performClick()
        assertNotNull(main.control("已选 1")); main.control("查看更早的消息").performClick()
        main.control("消息2").performClick(); assertNotNull(main.control("已选 2"))
        main.control("全选").performClick(); assertNotNull(main.control("已选 31"))
        main.control("消息3").performClick(); main.control("删除").performClick()
        assertNotNull(find("删除 30 条消息？")); finishDelete()
        ChatHistory(host).use { db ->
            assertEquals("消息3",db.allMessages("one").single().text); assertEquals("消息3",db.room("one")!!.title)
            assertEquals("不动",db.allMessages("two").single().text)
        }
        assertEquals("草稿",input.text.toString()); assertNotNull(main.control("发送"))
    }
    @Test fun inlineImageSelectionDeletesOneWholeMessageButKeepsFile() {
        host.prefs.edit().putString("chat_room","img").apply()
        val file=File(Pictures.dir(host),"retain.png").apply { writeBytes(byteArrayOf(1,2)) }
        val meta="""{"hide":true,"slots":[{"from":1,"to":4,"file":"retain.png","prompt":"花"}]}"""
        ChatHistory(host).use { it.add("img",ChatMessage("assistant","前[花]后",meta=meta)) }
        open(); val main=root(); find("查看大图").performLongClick(); find("多选").performClick()
        assertNotNull(main.control("已选 1")); main.control("删除").performClick(); finishDelete()
        assertTrue(file.exists()); ChatHistory(host).use {
            assertTrue(it.messageIds("img").isEmpty()); assertEquals("新对话",it.room("img")!!.title)
        }
    }
    @Test fun largeMessageSelectionIsScopedAndAtomic() {
        ChatHistory(host).use { db ->
            val keep=db.add("other",ChatMessage("user","留"))
            val sql=db.writableDatabase
            sql.beginTransaction()
            try { repeat(1050) { db.add("target",ChatMessage("user","msg$it")) }; sql.setTransactionSuccessful() }
            finally { sql.endTransaction() }
            val ids=db.messageIds("target")
            sql.execSQL("CREATE TRIGGER fail_last BEFORE DELETE ON turns WHEN old.body='msg1049' BEGIN SELECT RAISE(ABORT,'blocked'); END")
            assertThrows(android.database.sqlite.SQLiteException::class.java) { db.deleteMessages("target",ids) }
            assertEquals(1050,db.messageIds("target").size)
            sql.execSQL("DROP TRIGGER fail_last")
            db.deleteMessages("target",ids+keep)
            assertTrue(db.messageIds("target").isEmpty()); assertEquals(setOf(keep),db.messageIds("other"))
        }
    }
    @Test fun switchFollowsMasterAndRefreshesHome() {
        assertFalse(host.chatEnabled()); var changes = 0; host.refreshChatEntry = { changes++ }
        val panel = host.kxxySettings(View(host)) {}
        val switches = panel.tree().filterIsInstance<Switch>().toList()
        val chat = switches.single { it.text == "对话" }; val master = switches.first()
        master.performClick(); assertFalse(host.chatEnabled()); chat.performClick(); assertTrue(host.chatEnabled())
        master.performClick(); assertFalse(host.chatEnabled()); master.performClick(); assertTrue(host.chatEnabled())
        chat.performClick(); assertFalse(host.chatEnabled()); assertEquals(5,changes)
    }
    @Test fun roomsPersistAreIsolatedAndPaginate() {
        ChatHistory(host).use { db ->
            repeat(30) { db.add("one",ChatMessage("user","消息$it")) }
            db.add("two",ChatMessage("assistant","另一张图","x.png"))
        }
        ChatHistory(host).use { db ->
            assertEquals(2,db.rooms().size); assertEquals("消息0",db.rooms().first { it.id == "one" }.title)
            assertEquals("消息6",db.messages("one",24).first().text); assertEquals("消息5",db.messages("one",24,24).last().text)
            db.delete("one"); assertTrue(db.messages("one").isEmpty()); assertEquals("x.png",db.messages("two").single().image)
        }
    }
    @Test fun firstUseShowsImportAndHistory() {
        open(); val chat = root()
        find("选择或导入本地模型").performClick(); assertTrue(find("＋ 导入本地模型").isClickable)
        find("关闭").performClick()
        chat.tree().single { it.contentDescription == "会话列表" }.performClick()
        assertTrue(find("＋ 新建对话").isClickable)
        find("＋ 新建对话").performClick()
        chat.tree().single { it.contentDescription == "返回首页" }.performClick()
        assertNull(host.chatWindow)
    }
    @Test fun sendWithoutEngineOpensModelPickerAndKeepsText() {
        open(); val main = root()
        val input = main.tree().filterIsInstance<EditText>().single(); input.setText("帮我画一只猫")
        find("发送").performClick(); assertTrue(find("＋ 导入本地模型").isClickable)
        assertEquals("帮我画一只猫",input.text.toString())
        find("关闭").performClick()
    }
    @Test fun drawModeSheetSwitchesAndIsRemembered() {
        open(); val main = root()
        find("画图模式").performClick()
        find("模式智能").performClick()
        assertTrue(main.tree().filterIsInstance<TextView>().any { it.text == "画图 智能 ▾" })
        host.chatWindow!!.close(); open()
        assertTrue(root().tree().filterIsInstance<TextView>().any { it.text == "画图 智能 ▾" })
    }
    @Test fun dockShowsModelsDrawOptionsAndManagement() {
        open(); val main = root()
        main.tree().single { it.contentDescription == "配置" }.performClick()
        assertTrue(main.tree().filterIsInstance<TextView>().any { it.text == "自动画图" })
        assertTrue(main.tree().filterIsInstance<TextView>().any { it.text == "出图目标" })
        assertTrue(main.tree().filterIsInstance<TextView>().any { it.text == "收起" })
        find("收起").performClick()
        assertFalse(main.tree().filterIsInstance<TextView>().any { it.text == "收起" })
    }
    @Test fun warmupControlsOnlyAppearInManagement() {
        open(); val main = root()
        assertFalse(main.tree().any { it.contentDescription?.startsWith("预热") == true })
        find("更多").performClick(); find("模型管理").performClick()
        assertTrue(find("预热对话模型").isClickable)
        assertTrue(find("预热生图模型").isClickable)
        assertTrue(find("释放全部模型").isClickable)
        find("关闭").performClick()
        assertFalse(main.tree().any { it.contentDescription?.startsWith("预热") == true })
    }
    @Test fun modelSettingsAreIndependent() {
        open(); find("更多").performClick(); find("模型管理").performClick()
        find("对话模型自动预热").performClick(); find("生图模型常驻").performClick()
        assertTrue(host.prefs.getBoolean(ChatRuntime.AUTO,false))
        assertFalse(host.prefs.getBoolean(ChatRuntime.IMAGE_AUTO,false))
        assertTrue(host.prefs.getBoolean(ResidentOptions.ON,false))
        assertTrue((find("对话模型常驻") as Switch).isChecked)
    }
    @Test fun redrawOpensConfirmAndUsesLocalImagePath() {
        var request: LocalApi.Req? = null
        host.apiModel = { "MOSS-Image" }
        host.apiProps = { JSONObject().put("model","moss").put("width",1024).put("height",1024).put("steps",8) }
        host.apiGo = { req ->
            assertTrue(host.apiTask!!.chat); assertNotNull(host.apiTask!!.ticket); request = req; "blocked"
        }
        val roomId = "redraw"
        host.prefs.edit().putString("chat_room",roomId).apply()
        val file = File(Pictures.dir(host),"old.png").apply { writeBytes(byteArrayOf(1,2)) }
        ChatHistory(host).use { it.add(roomId,ChatMessage("assistant","月光，湖面",file.name,"MOSS · 1024 × 1024")) }
        open(); find("查看大图").performLongClick(); find("再画").performClick()
        assertNotNull(find("确认生图"))
        find("3:2").performClick(); find("确认生成").performClick()
        val sent = requireNotNull(request)
        assertEquals("月光，湖面",sent.prompt); assertEquals(1216,sent.w); assertEquals(832,sent.h)
        assertNull(host.apiTask); assertFalse(host.chatWindow!!.busy)
    }
    @Test fun directDrawWhenNoTextModelAndModeSmart() {
        val file = File(Pictures.dir(host),"example.png").apply { writeBytes(byteArrayOf(1,2)) }
        host.apiModel = { "MOSS-Image" }
        host.apiProps = { JSONObject().put("model","moss").put("width",1024).put("height",1024).put("steps",8) }
        host.apiGo = {
            val t = host.apiTask!!; t.file = file; t.w = 2048; t.h = 2048
            host.apiTask = null; t.latch.countDown(); null
        }
        val roomId = "direct"
        ChatHistory(host).use { it.saveRoom(Room(roomId,"新对话",System.currentTimeMillis(), roleId=ChatHistory.BUILTIN_ROLE, drawMode="smart")) }
        host.prefs.edit().putString("chat_room",roomId).apply()
        open(); val main = root()
        main.tree().filterIsInstance<EditText>().single().setText("湖边")
        find("发送").performClick()
        idleUntil { host.chatWindow?.busy == true }
        idleUntil { host.chatWindow?.busy == false && ChatHistory(host).use { it.messages(roomId).size >= 2 } }
        val turns = ChatHistory(host).use { it.messages(roomId) }
        assertEquals(2,turns.size); assertEquals("user",turns[0].role); assertEquals("湖边",turns[0].text)
        assertEquals("example.png",turns[1].image); assertEquals("湖边",turns[1].text); assertTrue(turns[1].details.contains("2048"))
        assertTrue(main.tree().any { it.contentDescription == "发送" })
        find("查看大图").performLongClick(); find("改描述").performClick()
        assertEquals("湖边",root().tree().filterIsInstance<EditText>().single().text.toString())
    }
    @Test fun pictureFramesFollowDecodedRatioAndKeepControlsUsable() {
        val sizes = listOf(512 to 512, 672 to 384, 384 to 672, 96 to 576, 416 to 608)
        host.prefs.edit().putString("chat_room","pictures").apply()
        ChatHistory(host).use { db ->
            for ((w,h) in sizes) {
                val file = File(Pictures.dir(host),"test-$w-$h.png")
                val bitmap = Bitmap.createBitmap(w,h,Bitmap.Config.ARGB_8888)
                file.outputStream().use { assertTrue(bitmap.compress(Bitmap.CompressFormat.PNG,100,it)) }
                bitmap.recycle()
                db.add("pictures",ChatMessage("assistant","画面描述".repeat(40),file.name,"模型 · 1024 × 1024"))
            }
        }
        open()
        val images = root().tree().filterIsInstance<ImageView>().filter { it.contentDescription == "查看大图" }.toList()
        assertEquals(sizes.size,images.size)
        val looper = org.robolectric.Shadows.shadowOf(android.os.Looper.getMainLooper())
        for (i in 0 until 200) { looper.idle(); if (images.all { it.drawable != null }) break; Thread.sleep(15) }
        for ((image,size) in images.zip(sizes)) {
            assertNotNull(image.drawable)
            val (w,h) = size
            val card = image.parent as LinearLayout
            assertEquals(1,card.childCount)
            assertTrue(image.isLongClickable)
            for (width in listOf(352,288,720)) {
                fun layoutCard() {
                    card.measure(View.MeasureSpec.makeMeasureSpec(width,View.MeasureSpec.AT_MOST),View.MeasureSpec.UNSPECIFIED)
                    card.layout(0,0,card.measuredWidth,card.measuredHeight)
                }
                layoutCard()
                assertEquals(ImageView.ScaleType.FIT_CENTER,image.scaleType)
                if (image.height == 460) assertEquals(460.0 * w / h,image.width.toDouble(),0.5)
                else assertEquals(image.width.toDouble() * h / w,image.height.toDouble(),0.5)
                assertTrue(image.height in 1..460 && card.width <= width)
                if (w == h) assertEquals(minOf(width,420),image.width)
                assertEquals(image.width,card.width); assertEquals(image.height,card.height)
                assertNull(card.background)
            }
        }
    }
    @Test fun chatFontAndCompactActionsPersist() {
        host.prefs.edit().putString("chat_room","compact").apply()
        ChatHistory(host).use { db ->
            db.add("compact",ChatMessage("assistant","旧的回答"))
            db.add("compact",ChatMessage("user","你好"))
            db.add("compact",ChatMessage("assistant","这是最新的回答"))
        }
        open(); val main=root()
        assertEquals(14f,(find("这是最新的回答") as TextView).textSize,0.1f)
        assertEquals(1,main.tree().filterIsInstance<TextView>().count { it.text=="重新生成" })
        assertTrue(find("旧的回答").isLongClickable)
        find("更多").performClick(); find("对话字号").performClick(); find("字号13").performClick()
        assertEquals(13f,main.tree().filterIsInstance<EditText>().single().textSize,0.1f)
        host.chatWindow!!.close(); open()
        assertEquals(13f,(find("你好") as TextView).textSize,0.1f)
    }
    @Test fun imageRatioOnlyChangesChatPreview() {
        host.prefs.edit().putString("chat_room","ratio").putInt("chat_ratio",4).apply()
        val f=File(Pictures.dir(host),"wide.png")
        f.outputStream().use { Bitmap.createBitmap(400,200,Bitmap.Config.ARGB_8888).compress(Bitmap.CompressFormat.PNG,100,it) }
        ChatHistory(host).use { it.add("ratio",ChatMessage("assistant","画面",f.name,"模型 · 400 × 200")) }
        open(); val main=root(); find("更多").performClick(); find("图片比例").performClick(); find("3:4").performClick(); find("完成").performClick()
        val image=main.tree().filterIsInstance<ImageView>().single { it.contentDescription=="查看大图" }
        assertEquals(ImageView.ScaleType.CENTER_CROP,image.scaleType)
        val card=image.parent as LinearLayout
        card.measure(View.MeasureSpec.makeMeasureSpec(300,View.MeasureSpec.AT_MOST),View.MeasureSpec.UNSPECIFIED)
        assertEquals(300,card.measuredWidth); assertEquals(400,card.measuredHeight)
        assertEquals(4,host.prefs.getInt("chat_ratio",-1)); assertEquals(2,host.prefs.getInt("chat_display_ratio",-1))
        assertFalse(main.tree().filterIsInstance<TextView>().any { it.text=="再画" || it.text=="模型 · 400 × 200" })
    }
    @Test fun promptOnlyWithoutTextModelQueuesDistinctImagesAndDoesNotReplay() {
        host.prefs.edit().putString("chat_room","markers").apply()
        val requests=mutableListOf<String>()
        host.apiModel={"MOSS-Image"}; host.apiProps={JSONObject().put("model","moss")}
        host.apiGo={ req ->
            requests.add(req.prompt)
            val task=host.apiTask!!
            task.file=File(Pictures.dir(host),"art-"+requests.size+".png").apply { writeBytes(byteArrayOf(1,2)) }
            host.apiTask=null; task.latch.countDown(); null
        }
        open(); val view=root()
        find("画图模式").performClick(); find("提示词生图设置").performClick(); find("abc").performClick()
        find("保存并启用提示词生图").performClick()
        val editor=view.tree().filterIsInstance<EditText>().single()
        editor.setText("清晨abc森林abc傍晚abc湖泊abc重复abc森林abc")
        view.tree().first { it.contentDescription=="发送" }.performClick()
        idleUntil { host.chatWindow?.busy==false }
        assertEquals(listOf("森林","湖泊"),requests)
        val data=ChatHistory(host).use { ChatHistory.metaOf(it.messages("markers").single()) }.getJSONArray("slots")
        assertEquals("art-2.png",data.getJSONObject(1).getString("file"))
        host.chatWindow!!.close(); open()
        assertEquals(2,root().tree().count { it.contentDescription=="查看大图" })
        root().tree().filterIsInstance<EditText>().single().setText("生图，帮我画一只猫 abc没结束")
        find("发送").performClick(); assertEquals(2,requests.size)
    }
    @Test fun queueWaitsForHomeToFinishAndCancellationSkipsPendingImages() {
        host.prefs.edit().putString("chat_room","queued").apply()
        ChatHistory(host).use { it.saveRoom(Room("queued","test",1,drawMode="prompt")) }
        host.apiModel={"MOSS-Image"}; host.apiProps={JSONObject().put("model","moss")}
        val jobs=mutableListOf<String>()
        host.apiGo={ req ->
            jobs.add(req.prompt); val task=host.apiTask!!
            task.file=File(Pictures.dir(host),"picture.png").apply { writeBytes(byteArrayOf(1)) }
            host.running=true; host.apiTask=null; task.latch.countDown(); null
        }
        open(); val main=root()
        main.tree().filterIsInstance<EditText>().single().setText("<local_img>A</local_img><local_img>B</local_img><local_img>C</local_img>")
        find("发送").performClick()
        Thread.sleep(120); org.robolectric.Shadows.shadowOf(android.os.Looper.getMainLooper()).idle()
        assertTrue(host.chatWindow!!.busy); assertEquals(listOf("A"),jobs)
        host.running=false; idleUntil { jobs.size==2 }; assertEquals(listOf("A","B"),jobs)
        find("停止").performClick(); host.running=false; idleUntil { !host.chatWindow!!.busy }
        assertEquals(listOf("A","B"),jobs)
        val data=ChatHistory(host).use { ChatHistory.metaOf(it.messages("queued").single()) }.getJSONArray("slots")
        assertTrue(data.getJSONObject(0).has("file")); assertFalse(data.getJSONObject(2).has("file"))
    }
    @Test fun markerConfirmationAndFailedJobRetry() {
        val config=ChatMarkers("【","】",confirm=true)
        host.prefs.edit().putString("chat_room","marked").putString(ChatMarkers.KEY,config.encode()).apply()
        ChatHistory(host).use { it.saveRoom(Room("marked","marked",1,drawMode="prompt")) }
        var count=0
        host.apiModel={"MOSS-Image"}; host.apiProps={JSONObject().put("model","moss")}
        host.apiGo={ count++; "stub" }
        open(); val main=root(); main.tree().filterIsInstance<EditText>().single().setText("【雨夜】")
        find("发送").performClick(); assertEquals(0,count); find("确认生成").performClick(); assertEquals(1,count)
        main.tree().filterIsInstance<TextView>().first { it.text.toString().contains("轻点重试") }.performClick()
        assertEquals("雨夜",root().tree().filterIsInstance<EditText>().single().text.toString())
        find("取消").performClick(); assertEquals(1,count)
    }
    private fun replyServer(vararg replies: String, blockFirst: Boolean=false, test: (java.util.concurrent.CountDownLatch)->Unit) {
        val release=java.util.concurrent.CountDownLatch(1)
        java.net.ServerSocket(0,5,java.net.InetAddress.getByName("127.0.0.1")).use { server ->
            host.prefs.edit().putString("chat_room","stream").apply()
            ChatHistory(host).use { db ->
                val c=db.saveConnection(Connection(model="stub",baseUrl="http://127.0.0.1:"+server.localPort))
                db.saveRoom(Room("stream","test",1,connId=c.id,drawMode="prompt"))
            }
            kotlin.concurrent.thread(isDaemon=true) {
                replies.forEachIndexed { i,body ->
                    val socket=runCatching { server.accept() }.getOrNull() ?: return@thread
                    socket.use {
                        val reader=it.getInputStream().bufferedReader(Charsets.ISO_8859_1)
                        var len=0
                        while(true) {
                            val h=reader.readLine().orEmpty(); if(h.isEmpty()) break
                            if(h.startsWith("Content-Length:",true)) len=h.substringAfter(':').trim().toInt()
                        }
                        repeat(len) { reader.read() }
                        val out=it.getOutputStream()
                        out.write("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n".toByteArray())
                        out.write(("data: {\"choices\":[{\"delta\":{\"content\":"+JSONObject.quote(body)+"}}]}\n\n").toByteArray());out.flush()
                        if(i==0 && blockFirst) release.await(6,java.util.concurrent.TimeUnit.SECONDS)
                        runCatching { out.write("data: {\"choices\":[],\"usage\":{\"completion_tokens\":7}}\n\ndata: [DONE]\n\n".toByteArray());out.flush() }
                    }
                }
            }
            try { open(); test(release) } finally { release.countDown() }
        }
    }
    @Test fun stopPreservesPartialAnswerAndContinueAppendsWithoutDuplicateTurns() {
        replyServer("山那边有一盏灯。","旅人回来了。",blockFirst=true) { release ->
            val main=root()
            main.tree().filterIsInstance<EditText>().single().setText("写故事"); find("发送").performClick()
            idleUntil { main.tree().filterIsInstance<TextView>().any { it.text.toString()=="山那边有一盏灯。" } }
            find("停止").performClick(); release.countDown()
            idleUntil { host.chatWindow?.busy==false }
            val old=ChatHistory(host).use { it.allMessages("stream") }
            assertEquals(listOf("写故事","山那边有一盏灯。"),old.map { it.text })
            assertTrue(ChatInline.active(ChatHistory.metaOf(old.last())).getBoolean("stopped"))
            host.chatWindow!!.close(); open(); find("继续生成").performClick()
            idleUntil { host.chatWindow?.busy==false }
            val next=ChatHistory(host).use { it.allMessages("stream") }
            assertEquals(listOf("写故事","山那边有一盏灯。旅人回来了。"),next.map { it.text })
            val data=ChatInline.active(ChatHistory.metaOf(next.last()))
            assertFalse(data.getBoolean("stopped"));assertTrue(data.getString("stats").contains("tok/s"))
            find("‹").performClick();assertNotNull(find("继续生成"))
        }
    }
    @Test fun stoppedAiTagDoesNotStartImageEngine() {
        var count=0; host.apiModel={"MOSS-Image"};host.apiProps={JSONObject().put("model","moss")};host.apiGo={count++;"stub"}
        replyServer("湖边<local_img>日落</local_img>。",blockFirst=true) { release ->
            val main=root(); main.tree().filterIsInstance<EditText>().single().setText("故事"); find("发送").performClick()
            idleUntil { main.tree().filterIsInstance<TextView>().any { it.text.toString()=="湖边。" } }
            find("停止").performClick(); release.countDown(); idleUntil { host.chatWindow?.busy==false }
            assertEquals(0,count);assertNotNull(find("继续生成"))
        }
    }
    @Test fun aiInlineImagesStayBetweenParagraphsEvenAfterChangingDelimiters() {
        val prompts=mutableListOf<String>(); host.apiModel={"MOSS-Image"};host.apiProps={JSONObject().put("model","moss")}
        host.apiGo={ req ->
            prompts.add(req.prompt); val task=host.apiTask!!
            task.file=File(Pictures.dir(host),"inline.png").apply { writeBytes(byteArrayOf(1,2)) }
            host.apiTask=null; task.latch.countDown(); null
        }
        replyServer("开头<local_img>月夜</local_img>结尾") {
            root().tree().filterIsInstance<EditText>().single().setText("故事");find("发送").performClick()
            idleUntil { host.chatWindow?.busy==false }
            host.chatWindow!!.close(); host.prefs.edit().putString(ChatMarkers.KEY,ChatMarkers("abc","abc").encode()).apply(); open()
            val all=root().tree().toList()
            val image=all.indexOf(find("查看大图"));assertTrue(image>all.indexOf(find("开头")));assertTrue(image<all.indexOf(find("结尾")))
            assertEquals(listOf("月夜"),prompts)
        }
    }
    @Test fun smallScreenSelectionKeepsToolbarAndHighlightsVisible() {
        host.prefs.edit().putString("chat_room","0").apply()
        ChatHistory(host).use { db -> repeat(35) { db.add(it.toString(),ChatMessage("user","第$it 段")) } }
        fun layout(v: View) {
            v.measure(View.MeasureSpec.makeMeasureSpec(320,View.MeasureSpec.EXACTLY),View.MeasureSpec.makeMeasureSpec(540,View.MeasureSpec.EXACTLY))
            v.layout(0,0,320,540)
        }
        open(); val main=root(); find("会话列表").performClick(); val list=root()
        find("多选").performClick(); find("全选").performClick(); layout(list)
        assertTrue(find("已选 35").width>=48); assertTrue(find("删除").height>=44)
        val scroll=list.tree().filterIsInstance<ScrollView>().single()
        assertTrue(scroll.height>80); assertTrue(scroll.canScrollVertically(1))
        val row=find("第8 段").parent.parent as View
        assertTrue(row.isSelected); find("取消").performClick(); assertFalse(row.isSelected)
        find("关闭").performClick(); main.control("第0 段").performLongClick(); find("多选").performClick()
        layout(main); assertTrue(main.control("第0 段").isSelected)
        assertTrue(main.control("删除").width>=44); main.control("取消").performClick()
        assertTrue(main.control("第0 段").isLongClickable)
    }
    @Test fun smallScreenFitsBothThemes() {
        for (light in listOf(false,true)) {
            Look.light = light; open()
            val v = root()
            v.measure(View.MeasureSpec.makeMeasureSpec(320,View.MeasureSpec.EXACTLY), View.MeasureSpec.makeMeasureSpec(610,View.MeasureSpec.EXACTLY))
            v.layout(0,0,320,610)
            assertTrue(find("发送").width >= 44); assertTrue(find("会话列表").height >= 44)
            assertTrue(v.tree().filterIsInstance<EditText>().single().width >= 100)
            host.chatWindow!!.close()
        }
        Look.light = false
    }
}
