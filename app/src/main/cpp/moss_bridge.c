#include <jni.h>
#include <stdint.h>
#include <string.h>
#include "moss_math.h"

// App-owned direct ByteBuffer only. Never borrow K2 pointers or pin arrays across inference.
static float *sequence(JNIEnv *e, jobject seq, jsize count, jlong *capacity) {
    if (!seq || count <= 0 || count % MOSS_D) return NULL;
    jlong bytes = (*e)->GetDirectBufferCapacity(e, seq);
    if (bytes < (jlong)count * 4 || bytes % (4 * MOSS_D)) return NULL;
    *capacity = bytes / 4;
    float *p = (*e)->GetDirectBufferAddress(e, seq);
    return (uintptr_t)p % _Alignof(float) ? NULL : p;
}

JNIEXPORT jboolean JNICALL Java_dev_kroma_open_MossBridge_pack(
        JNIEnv *e, jobject self, jobject seq, jfloatArray image, jfloatArray bias,
        jfloatArray text, jint tokens) {
    if (!image || !text || tokens < 0) return JNI_FALSE;
    const jsize n = (*e)->GetArrayLength(e, image);
    const jlong nt = (jlong)tokens * MOSS_D;
    jlong capacity;
    float *p = sequence(e, seq, n, &capacity);
    if (!p || n + nt > capacity || nt > (*e)->GetArrayLength(e, text)) return JNI_FALSE;
    float b[MOSS_D];
    if (bias) {
        if ((*e)->GetArrayLength(e, bias) != MOSS_D) return JNI_FALSE;
        (*e)->GetFloatArrayRegion(e, bias, 0, MOSS_D, b);
    }
    (*e)->GetFloatArrayRegion(e, image, 0, n, p);
    if (!moss_bias(p, n / MOSS_D, bias ? b : NULL)) return JNI_FALSE;
    if (nt) (*e)->GetFloatArrayRegion(e, text, 0, (jsize)nt, p + n);
    memset(p + n + nt, 0, (capacity - n - nt) * sizeof(float));
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL Java_dev_kroma_open_MossBridge_head(
        JNIEnv *e, jobject self, jobject seq, jfloatArray out, jfloatArray norm, jfloatArray mod) {
    if (!out || !norm || !mod || (*e)->GetArrayLength(e, norm) != MOSS_D ||
        (*e)->GetArrayLength(e, mod) != 2 * MOSS_D) return JNI_FALSE;
    const jsize n = (*e)->GetArrayLength(e, out);
    jlong capacity;
    float *p = sequence(e, seq, n, &capacity);
    if (!p) return JNI_FALSE;
    float w[MOSS_D], m[2 * MOSS_D];
    (*e)->GetFloatArrayRegion(e, norm, 0, MOSS_D, w);
    (*e)->GetFloatArrayRegion(e, mod, 0, 2 * MOSS_D, m);
    moss_head(p, n / MOSS_D, w, m);
    (*e)->SetFloatArrayRegion(e, out, 0, n, p);
    return JNI_TRUE;
}
