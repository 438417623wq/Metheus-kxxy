#include <assert.h>
#include <stdio.h>
#include "../../main/cpp/moss_vdec_policy.h"

int main(void) {
    assert(moss_vdec_keep_io(512, 512));
    assert(moss_vdec_keep_io(384, 512));
    assert(!moss_vdec_keep_io(704, 704));
    assert(!moss_vdec_keep_io(512, 768));
    assert(!moss_vdec_keep_io(768, 768));
    assert(!moss_vdec_keep_io(640, 960));
    assert(!moss_vdec_keep_io(0, 512));
    assert(!moss_vdec_keep_io(-8, 512));
    assert(moss_vdec_can_reuse_io(1, 100, 200, 300, 80, 200, 299));
    assert(!moss_vdec_can_reuse_io(1, 100, 199, 300, 80, 200, 299));
    assert(!moss_vdec_can_reuse_io(0, 100, 200, 300, 80, 200, 299));
    puts("moss_vdec_policy_test OK");
    return 0;
}
