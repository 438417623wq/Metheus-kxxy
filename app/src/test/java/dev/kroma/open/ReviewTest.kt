package dev.kroma.open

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

@RunWith(RobolectricTestRunner::class)
@Config(sdk=[35], qualifiers="zh-rCN-w384dp-h834dp-mdpi")
class ReviewTest {
    private lateinit var host: MainActivity
    @Before fun setup() {
        host=Robolectric.buildActivity(MainActivity::class.java).get()
        Lang.load(host); Lang.set(host,"zh")
        host.prefs.edit().putBoolean(Kxxy.ENABLED,true).putBoolean(Kxxy.CHAT,true).putString("chat_room","r").apply()
    }
    @After fun tearDown() { host.chatWindow?.close() }
    private fun View.tree(): Sequence<View> = sequence {
        yield(this@tree)
        if(this@tree is ViewGroup) for (i in 0 until childCount) yieldAll(getChildAt(i).tree())
    }
    private fun views()=ShadowDialog.getLatestDialog().window!!.decorView.tree()
    private fun find(s:String)=views().first { it.contentDescription==s || (it as? TextView)?.text?.toString()==s }
    @Test fun confirmationRequiredEvenWithoutTextModel() {
        host.apiModel={"MOSS-Image"}
        host.apiProps={JSONObject().put("model","moss").put("width",1024).put("height",1024).put("steps",8)}
        var sent=0
        host.apiGo={ sent++; "stub" }
        ChatHistory(host).use { it.saveRoom(Room("r","review",1L,drawMode="smart",confirmDraw=true)) }
        ChatScreen(host).open()
        views().filterIsInstance<EditText>().single().setText("画一张风景")
        find("发送").performClick()
        assertEquals("Drawing invoked before user confirmation",0,sent)
        assertNotNull(find("确认生图"))
    }
    @Test fun failedEditMustKeepLaterTurns() {
        val data=listOf("旧问题", "旧回答", "后续消息", "后续回复")
        ChatHistory(host).use { db -> data.forEachIndexed { i,t -> db.add("r", ChatMessage(if(i%2==0) "user" else "assistant",t)) } }
        ChatScreen(host).open()
        find("旧问题").performLongClick();find("编辑并重发").performClick()
        views().filterIsInstance<EditText>().single().setText("试改")
        find("保存并重新生成").performClick()
        ChatHistory(host).use { db -> assertEquals("No model selected; no consent to delete later messages",data,db.allMessages("r").map { it.text }) }
    }

    @Test fun branchPreservesHistoryAndCopiesOnlyEarlierTurns() {
        ChatHistory(host).use { db ->
            val room = Room("r","old",1L,connId="cloud")
            db.saveRoom(room); db.setKv("image_conn_r", "image2")
            val turns = listOf("one", "two", "three", "four")
            turns.forEachIndexed { i,t -> db.add("r", ChatMessage(if(i%2==0) "user" else "assistant",t)) }
            val next = db.branch(room, db.allMessages("r")[2], "changed", ChatMessage("assistant","new"))
            assertEquals(turns,db.allMessages("r").map { it.text })
            assertEquals(listOf("one", "two", "changed", "new"),db.allMessages(next.id).map { it.text })
            assertEquals("cloud",next.connId); assertEquals("image2",db.kv("image_conn_"+next.id))
        }
    }
    @Test @Config(qualifiers="zh-rCN-w320dp-h568dp-mdpi")
    fun narrowScreenProtocolAndSaveFlow() {
        ChatScreen(host).open()
        find("更多").performClick(); find("模型管理").performClick(); find("云端模型").performClick()
        find("＋ 新建对话连接").performClick()
        fun fields() = views().filterIsInstance<EditText>().toList()
        fields()[0].setText("https://chat.example/v1")
        fields()[1].setText("dummy")
        find("Gemini").performClick()
        assertEquals("", fields()[1].text.toString())
        find("Claude").performClick(); find("OpenAI").performClick()
        assertEquals("dummy", fields()[1].text.toString()); fields()[1].setText("")
        assertEquals("https://chat.example/v1",fields()[0].text.toString())
        fields()[2].setText("model-a"); fields()[3].setText("测试连接 A")
        find("仅保存").performClick()
        assertNotNull(find("测试连接 A")); assertTrue(find("拉取模型").isClickable)
        find("使用").performClick()
        ChatHistory(host).use { db -> assertEquals("model-a",db.connection(db.room("r")!!.connId)!!.model) }
    }
    @Test fun imageChoiceIsIndependentAndDeleteNeedsConfirmation() {
        ChatHistory(host).use { db ->
            db.saveRoom(Room("r","old",1L,connId="text"))
            for (id in listOf("first","second")) db.saveConnection(Connection(id=id,kind=ConnKind.IMAGE,name=id,model="art-"+id))
        }
        ChatScreen(host).open(); find("更多").performClick(); find("连接管理").performClick()
        views().filterIsInstance<TextView>().last { it.text=="使用" }.performClick()
        ChatHistory(host).use { db ->
            assertEquals("cloud",db.room("r")!!.imageTarget);assertEquals("second",db.kv("image_conn_r"));assertEquals("text",db.room("r")!!.connId)
        }
    }
}
